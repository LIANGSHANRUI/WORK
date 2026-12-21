"""FastAPI 应用入口。

启动方式：
    uv run uvicorn app.main:app --reload --port 8000

本模块负责：
1. 创建 FastAPI 应用实例并挂载业务路由（app.api.routes）；
2. 注册 trace_id 中间件：为每个请求生成/透传链路追踪 ID，写入 request.state 并回写到响应头；
3. 注册全局异常处理器：统一把 HTTP 异常和未捕获异常包装成
   {"code", "message", "data", "trace_id"} 结构的响应；
4. 提供 /health 健康检查接口。
"""

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router as api_router

# 创建应用实例；title/version 会展示在 Swagger 文档（/docs）中
app = FastAPI(title="DingAgent API", version="0.1.0")

# 挂载所有业务接口路由（前缀 /api/v1，统一鉴权在路由层通过 Depends(verify_token) 完成）
app.include_router(api_router)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """HTTPException 统一异常处理。

    - 如果路由层抛出的 detail 已经是标准信封结构（含 code 字段），直接原样返回；
    - 否则（例如 FastAPI 参数校验失败、404 等默认异常）补全为统一信封结构。
    """
    tid = getattr(request.state, "trace_id", "")
    if isinstance(exc.detail, dict) and "code" in exc.detail:
        content = exc.detail
    else:
        content = {"code": exc.status_code, "message": str(exc.detail), "data": {}, "trace_id": tid}
    return JSONResponse(status_code=exc.status_code, content=content)


@app.middleware("http")
async def trace_id_middleware(request: Request, call_next):
    """链路追踪中间件。

    优先使用调用方传入的 X-Trace-Id 请求头；没有则生成一个 uuid 十六进制串。
    该 ID 同时保存到 request.state.trace_id（供路由与异常处理器使用）
    并写回响应头，便于跨系统排查问题。
    """
    tid = request.headers.get("X-Trace-Id") or uuid.uuid4().hex
    request.state.trace_id = tid
    response = await call_next(request)
    response.headers["X-Trace-Id"] = tid
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """兜底异常处理：记录完整堆栈日志，向客户端返回 500 统一信封，避免泄露内部细节。"""
    logging.getLogger("api").exception("unhandled error trace_id=%s", getattr(request.state, "trace_id", ""))
    tid = getattr(request.state, "trace_id", "")
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "internal error", "data": {}, "trace_id": tid},
    )


@app.get("/health")
async def health():
    """健康检查接口，供 Docker / 负载均衡探活使用。"""
    return {"status": "ok"}
