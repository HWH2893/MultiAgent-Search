from agent.subagents.knowledge_base_agent import knowledge_base_agent
from agent.subagents.database_query_agent import database_query_agent
from agent.subagents.network_search_agent import network_search_agent
# from langgraph.checkpoint.sqlite import SqliteSaver
# import sqlite3
# [MOD-PERSIST 2026-12-03] 改用异步 SQLite checkpointer，恢复跨服务重启的对话上下文
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
# [MOD-PERSIST 2026-12-03] 内存版 checkpointer 已停用（保留注释便于回退）
# from langgraph.checkpoint.memory import InMemorySaver



# main_agent tool导入
from tools.markdown_tools import generate_markdown
from tools.pdf_tools import convert_md_to_pdf
from tools.upload_file_read_tool import read_file_content

from deepagents import create_deep_agent

from agent.llm import model
from agent.prompts import main_agent_content

# [MOD-CLEAN 2026-12-05] 用于按配置决定是否挂载知识库/数据库子智能体
from rawflow.rag_config import is_ragflow_configured
from tools.db_tools import is_db_configured

from api.monitor import monitor
import asyncio
import uuid
import shutil
from pathlib import Path

from api.context import set_session_context, reset_session_context, set_thread_context

from langchain_core.messages import AIMessage

# 持久化 checkpoint：使用 SQLite 替代内存存储
# 服务重启后对话历史不丢失，支持多轮对话上下文
checkpoint_db_path = Path(__file__).parents[1] / "data" / "checkpoints.db"
checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
## _conn = sqlite3.connect(str(checkpoint_db_path), check_same_thread=False)
## checkpointer = SqliteSaver(_conn)
# [MOD-PERSIST 2026-12-03] 不在模块顶层创建连接/Agent，原因：
#   1. AsyncSqliteSaver.__init__ 会调用 asyncio.get_running_loop()，必须在事件循环内实例化；
#   2. aiosqlite 的工作线程是非 daemon 的，连接必须显式关闭，否则进程退出会挂住。
#   改为下方 _get_agent() 在首次请求时懒加载创建。
# _conn = aiosqlite.connect(str(checkpoint_db_path))
# checkpointer = AsyncSqliteSaver(_conn)
# 内存版 checkpoint（服务重启后对话历史不保留）
# checkpointer = InMemorySaver()



# [MOD-PERSIST 2026-12-03] 由模块级 main_agent 改为工厂函数：checkpointer 需在事件循环内注入
def _create_agent(checkpointer):
    """创建主智能体（checkpointer 由调用方提供，必须已就绪）。"""
    # [MOD-CLEAN 2026-12-05] 只挂载已配置的子智能体，避免占位地址导致无效调用与超时
    # （RAGFlow 客户端也已改为 tools/ragflow_tools.py 中的懒加载）
    subagents = [network_search_agent]
    if is_db_configured():
        subagents.insert(0, database_query_agent)
    if is_ragflow_configured():
        subagents.append(knowledge_base_agent)
    return create_deep_agent(
        model=model,
        system_prompt=main_agent_content['system_prompt'],
        tools=[generate_markdown, convert_md_to_pdf, read_file_content],
        checkpointer=checkpointer,
        subagents=subagents,
    )


# [MOD-PERSIST 2026-12-03] 懒加载单例：首次请求时在事件循环内创建 AsyncSqliteSaver
_agent = None
_agent_conn = None
_agent_lock = asyncio.Lock()

# [MOD-RUNNING 2026-12-05] 正在执行的 thread_id 集合，供接口查询并防止同一会话重复提交
RUNNING_THREADS = set()


async def _get_agent():
    """获取（首次调用时创建）带 SQLite 持久化的主智能体。"""
    global _agent, _agent_conn
    if _agent is None:
        async with _agent_lock:
            if _agent is None:
                # 表结构由 AsyncSqliteSaver 首次读写时自动 setup，无需手动建表
                _agent_conn = await aiosqlite.connect(str(checkpoint_db_path))
                _agent = _create_agent(AsyncSqliteSaver(_agent_conn))
    return _agent


async def close_checkpointer():
    """[MOD-PERSIST 2026-12-03] 服务退出时关闭 SQLite 连接，避免 aiosqlite 非 daemon 线程挂住进程。"""
    global _agent, _agent_conn
    if _agent_conn is not None:
        await _agent_conn.close()
        _agent_conn = None
        _agent = None


# [MOD-RESUME 2026-12-05] 读取指定线程的历史消息，供前端刷新/重启后恢复会话
async def get_thread_history(thread_id):
    """返回 [{"role": "user"|"assistant", "content": str}, ...]。"""
    agent = await _get_agent()
    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    messages = (state.values or {}).get("messages", []) if state else []

    def _to_text(content):
        # 部分模型把内容返回为分段列表，这里统一拼成纯文本
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return content if isinstance(content, str) else str(content or "")

    # [MOD-RESULT 2026-12-05] 按“轮次”整理，某轮没有最终回复时用 task 子智能体输出兜底，
    # 保证刷新后看到的历史与实时页面的兜底结果一致
    turns = []
    current = None
    for msg in messages:
        role = getattr(msg, "type", "")
        if role == "human":
            content = _to_text(getattr(msg, "content", ""))
            # 去掉后端拼接进用户消息的【工作环境指令】，只保留原始提问
            content = content.split("【工作环境指令】")[0].strip()
            if not content:
                continue
            current = {"user": content, "assistants": [], "task_outputs": []}
            turns.append(current)
            continue

        if current is None:
            continue

        if role == "ai":
            # 跳过带工具调用的中间推理，只保留最终回复
            if getattr(msg, "tool_calls", None):
                continue
            content = _to_text(getattr(msg, "content", "")).strip()
            if content:
                current["assistants"].append(content)
        elif role == "tool" and getattr(msg, "name", "") == "task":
            content = _to_text(getattr(msg, "content", "")).strip()
            if content:
                current["task_outputs"].append(content)

    history = []
    for turn in turns:
        history.append({"role": "user", "content": turn["user"]})
        if turn["assistants"]:
            for content in turn["assistants"]:
                history.append({"role": "assistant", "content": content})
        elif turn["task_outputs"]:
            # [MOD-RESULT 2026-12-05] 取该轮最长的一份子智能体报告作为兜底答案
            history.append({"role": "assistant", "content": max(turn["task_outputs"], key=len)})
    return history


# [MOD-RESUME 2026-12-05] 列出数据库中已持久化的会话线程，供前端“导入历史会话”使用
async def list_threads():
    """返回按最近写入排序的 thread_id 列表。"""
    await _get_agent()
    try:
        async with _agent_conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(rowid) DESC"
        ) as cur:
            rows = await cur.fetchall()
    except Exception:
        return []
    # [MOD-RUNNING 2026-12-05] 同时返回运行状态，供前端恢复时判断
    return [
        {"thread_id": row[0], "running": row[0] in RUNNING_THREADS}
        for row in rows if row and row[0]
    ]


# 执行
"""
  1. 执行主智能体 一定选异步，原因：对应多个客户端
  2. 什么时候触发我们智能体的调用或者执行？？？
  3. 客户端 -》 api/task -> fastapi 接口 -》 异步执行 -》 main_agent的运行 （异步方法）
  4. main_agent执行stream流式处理 -》 调用工具 -》 已经埋好了点  
                                   调用子智能体 -》 结果解析 -》 name = task -> monitor -> 发送子智能体
                                   调用最终结果 -》 结果 -》 monitor -> 发送结果的方法
                                   开启调用以后 -》 当前会话 -》 文件夹地址 -》 推送到前端
"""



project_root_path = Path(__file__).parents[1].resolve() # 绝对 解析路径标识以及软连接
# project_root_path = Path(__file__).parents[1].absolute() # 绝对
# main_agent.invoke()
# main_agent.stream()
# main_agent.astream() [选他]
async def run_deep_agent(task_query,session_id):
    """
    定义流式+异步执行主智能体！！
    执行过程中，返回  会话文件化返回  调用子智能体  调用最终结果 （monitor）
    task_query: 前端提问的问题
    session_id: 每个前端会话对应的标识 （1.存储session_id ContextVars 2.session_id 给他创建对应的output输出地址）
    """
    print(f"当前会话的main_agent开始执行了！ 会话id:{session_id}")
    # 准备工作 【1. session_dir（前端） 2. relative_session_dir (大模型) 3. 上传的文件拼接上传文件专属提示词】
    # project_root_path / output / session_session_id(uuid)
    # 当前会话存储生成文件的专属文件夹
    session_dir = project_root_path / "output" / f"session_{session_id}"
    # 文件夹可能没有，第一次请求要创建
    session_dir.mkdir(parents=True, exist_ok=True)
    # \  \n \t -> /
    session_dir_str = str(session_dir).replace("\\","/")
    # 获取相对文件夹
    # session_dir : project_root_path / output / session_session_id(uuid)
    # project_root_path : project_root_path
    # relative_session_dir_str: / output / session_session_id(uuid)
    relative_session_dir_str = str(session_dir.relative_to(project_root_path)).replace("\\","/")

    #处理上传文件 （updated / session_session_id）
    updated_dir_path = project_root_path / "updated" / f"session_{session_id}"
    updated_info_prompt = "" # 有上传文件，拼接上传文件专属解析位置的提示词
    if updated_dir_path.exists():
        # 有
        files = [ f.name  for f in updated_dir_path.iterdir()  if f.is_file()]
        # 将上传文件统一赋值到 output_dir 方便前端统一读取 session_dir
        if files:
            for filename in files:
                # 将原文件 -》 复制 -》 目标文件中  （copy2 保留原文件修改时间和权限等元数据）
                shutil.copy2(updated_dir_path / filename, session_dir / filename)
            # 构建提示词！告诉大模型，有上传文件，你要读取上传文件！！
            updated_info_prompt = (f"\n    [已上传文件] 已加载到工作目录:\n" +
                             "\n".join([f"    - {f}" for f in files]) +
                             "\n    请优先使用工具（read_file_content）读取并参考这些文件。")

    # 继续准备 1. 当前会话的对应的session_id session_dir 存储到contextVars [后续工具获取，socket -> 推送消息] 2.调用monitor给前端推送session_dir信息
    session_dir_token = set_session_context(session_dir_str)  # 存储的当前会话对应的文件夹地址
    session_id_token = set_thread_context(session_id)  #获取当前会话的session_id对应socket

    monitor.report_session_dir(session_dir_str)  # 当前会话对应的文件夹地址推送给起前端！

    # 执行main_agent
    config = {
        "configurable":{
            "thread_id":session_id
        }
    }

    # 构建提示词
    path_instruction = f"""
    【工作环境指令】
    工作目录: {relative_session_dir_str}
    {updated_info_prompt}

    规则：
    1. 新生成文件必须保存到工作目录：'{relative_session_dir_str}/filename'
    2. 读取已上传的文件时，请直接将文件名（例如：'开篇.txt'）作为 filename 参数传入（read_file_content）读取工具，不要带上任何目录前缀。
    3. 使用相对路径，禁止使用绝对路径
    4. 若存在上传文件，请先分析内容
    """
    # 反馈结果
    # [MOD-RESULT 2026-12-05] 最终结果兜底：记录模型带工具调用的文字和子智能体输出
    reported = False
    fallback_ai_content = None
    fallback_task_output = None
    try:
        # [MOD-PERSIST 2026-12-03] 首次调用时创建持久化 Agent，后续复用同一实例
        agent = await _get_agent()
        # 执行
        async for chunk in agent.astream({
            "messages":[
                {
                    "role":"user","content":task_query+path_instruction
                }
            ]
        },config=config):
            # {"model [大模型决定调用工具 子智能体  最终结果] / tools" : {messages:[xxx...]}}
            for node_name,state in chunk.items():
                if not state or "messages" not in state: continue
                messages = state["messages"]
                if messages and isinstance(messages,list):
                    last_msg = messages[-1]
                    if node_name == 'model':
                        if last_msg.tool_calls:
                            # [MOD-RESULT 2026-12-05] 记录“文字+工具调用”的消息，作为兜底
                            if last_msg.content:
                                fallback_ai_content = last_msg.content
                            # 工具和子智能体
                            for tool_call in last_msg.tool_calls:
                                """
                                  tool_call = {
                                      name: task
                                      args:{
                                          subagent_type:子智能体的名字
                                          description:子智能体的描述
                                      }
                                  }                                
                                """
                                if tool_call['name'] == 'task':
                                    # 调用某个子智能体
                                    monitor.report_assistant(tool_call['args']['subagent_type'],{'description':tool_call['args']['description']})
                        elif last_msg.content:
                            # 最终结果
                            print(f"主智能体执行结果，最终结果：{last_msg.content[:100]}")
                            monitor.report_task_result(last_msg.content)
                            reported = True
                    elif node_name == 'tools':
                        # [MOD-RESULT 2026-12-05] 收集子智能体返回内容，取最长的一份作为兜底
                        for msg in messages:
                            if getattr(msg, "type", "") == "tool" and getattr(msg, "name", "") == "task":
                                content = getattr(msg, "content", "")
                                if isinstance(content, str) and content.strip():
                                    if fallback_task_output is None or len(content) > len(fallback_task_output):
                                        fallback_task_output = content

        # [MOD-RESULT 2026-12-05] 流结束仍没有最终回复时兜底，避免页面一直没有结果
        if not reported:
            fallback = fallback_task_output or fallback_ai_content
            if fallback:
                print(f"主智能体执行结果，最终结果(兜底)：{fallback[:100]}")
                monitor.report_task_result(fallback)
            else:
                monitor.report_task_result("（本轮模型未返回内容，请重试。）")

    except Exception as e :
        # 报错推送错误信息给前端
        monitor._emit("error",f"执行主智能发生异常信息：{str(e)}")
    finally:
        # 释放存储的地址和session_id
        reset_session_context(session_dir_token, session_id_token)

