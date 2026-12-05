import os
from dotenv import load_dotenv
from typing import Tuple, Optional

def _load_ragflow_env() -> Tuple[Optional[str], Optional[str]]:
    """
    加载 RAGFlow 环境变量（优先读取项目根目录 .env，兼容系统环境变量）
    返回值：(api_key, base_url) → 缺失则返回 None
    """
    # 优先加载项目根目录的 .env 文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(current_dir, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
    else:
        load_dotenv()  # 无则加载系统环境变量

    api_key = os.getenv("RAGFLOW_API_KEY")
    base_url = os.getenv("RAGFLOW_API_URL")
    return api_key, base_url


# [MOD-CLEAN 2026-12-05] 判断 RAGFlow 是否已配置真实地址与密钥（模板占位值视为未配置）
def is_ragflow_configured() -> bool:
    api_key, base_url = _load_ragflow_env()
    if not api_key or not base_url:
        return False
    if "your-" in base_url or "your-" in api_key:
        return False
    return True