"""全局配置模块。

职责：
1. 计算项目根目录 ROOT，并加载根目录下的 .env 环境变量文件；
2. 提供统一的 env() 读取入口，供连接器、服务层读取配置。

注意：load_dotenv 默认不会覆盖已存在的进程环境变量，
因此部署时通过系统环境变量注入的配置优先级高于 .env 文件。
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 本文件位于 <项目根>/app/config.py，parent 为 app 目录，parent.parent 为项目根目录
ROOT = Path(__file__).resolve().parent.parent
# 在模块首次导入时加载项目根目录的 .env（文件不存在时静默跳过）
load_dotenv(ROOT / ".env")


def env(key: str, default: str = "") -> str:
    """读取环境变量。

    Args:
        key: 环境变量名。
        default: 未配置时返回的默认值，默认为空字符串。

    Returns:
        环境变量字符串值；未设置时返回 default。
    """
    return os.getenv(key, default)
