"""API 层公共依赖。

包含：
1. _envelope：构造统一响应信封；
2. trace_id_of：从请求上下文中取出 trace_id；
3. verify_token：路由级鉴权依赖，校验 Authorization: Bearer <INTERNAL_API_TOKEN>。
"""

import hmac

from fastapi import Header, HTTPException, Request

from app.config import env


def _envelope(code: int, message: str, data=None, trace_id: str = "") -> dict:
    """构造统一响应信封 {"code", "message", "data", "trace_id"}。

    data 为 None 时替换为空字典，保证响应结构稳定。
    """
    return {"code": code, "message": message, "data": data or {}, "trace_id": trace_id}


def trace_id_of(request: Request) -> str:
    """取出本次请求的 trace_id（由 main.py 中的中间件写入 request.state）。"""
    return getattr(request.state, "trace_id", "")


async def verify_token(request: Request, authorization: str | None = Header(default=None)):
    """校验 Authorization: Bearer <INTERNAL_API_TOKEN>。未配置 token 时一律拒绝。

    安全策略：
    - 环境变量 INTERNAL_API_TOKEN 未配置时直接拒绝所有请求（fail-closed），避免裸奔；
    - 使用 hmac.compare_digest 做常量时间比较，防止时序攻击；
    - 校验失败统一抛出 401 HTTPException，detail 为统一信封结构。

    Args:
        request: 当前请求对象，用于获取 trace_id。
        authorization: 请求头 Authorization，由 FastAPI 从 Header 注入。

    Returns:
        校验通过返回 True（实际返回值未被使用，仅用于依赖注入）。
    """
    tid = trace_id_of(request)
    expected = env("INTERNAL_API_TOKEN")
    # 未配置服务端 token：拒绝服务
    if not expected:
        raise HTTPException(
            status_code=401,
            detail=_envelope(401, "INTERNAL_API_TOKEN 未配置", trace_id=tid),
        )
    # 缺少 Bearer 前缀
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail=_envelope(401, "缺少 Authorization: Bearer <token>", trace_id=tid),
        )
    # 去掉 "Bearer " 前缀并去除首尾空白后做常量时间比较
    provided = authorization[len("Bearer "):].strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail=_envelope(401, "无效的 token", trace_id=tid),
        )
    return True
