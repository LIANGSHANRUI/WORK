"""钉钉 OpenAPI 通用客户端（app.dingtalk 包底层模块）。

主要能力：
1. get_access_token：获取并缓存企业内部应用 accessToken（缓存在 Redis，TTL 提前 5 分钟过期）；
2. dingtalk_request：统一发起新版 OpenAPI 请求，自动附加 x-acs-dingtalk-access-token 请求头；
3. 重试策略：仅对 429、5xx 和 401（token 失效）进行指数退避重试，业务 4xx 直接抛 DingTalkError。

错误体系：
- DingTalkError：不可重试的上游业务错误（携带 HTTP 状态码与响应体），路由层会转换为 502 响应；
- _Retryable：内部可重试错误，交给 tenacity 控制重试次数与退避时间。
"""

import logging

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import env
from app.connector.redis_client import get_redis

logger = logging.getLogger("dingtalk")

# 钉钉新版获取企业内部应用 accessToken 的接口地址
TOKEN_URL = "https://api.dingtalk.com/v1.0/oauth2/accessToken"


class DingTalkError(Exception):
    """钉钉接口业务错误（非可重试）。

    Attributes:
        status_code: 钉钉返回的 HTTP 状态码（或本地配置错误时使用的 500）。
        body: 钉钉响应体（解析后的 JSON 或截断的文本）。
    """

    def __init__(self, status_code: int, message: str, body=None):
        super().__init__(f"DingTalk HTTP {status_code}: {message}")
        self.status_code = status_code
        self.body = body


class _Retryable(Exception):
    """429 / 5xx 等可重试错误。"""


async def get_access_token(force_refresh: bool = False) -> str:
    """获取企业内部应用 accessToken。

    流程：
    1. 从环境变量读取 DINGDING_ID / DINGDING_SECRET，缺失则直接报错；
    2. 非强制刷新时优先读 Redis 缓存（key: ding:token:{client_id}）；
    3. 缓存未命中或强制刷新时调用钉钉接口换取新 token；
    4. 按 expireIn - 300 秒计算缓存 TTL（至少 60 秒），提前过期避免边界失效。

    Args:
        force_refresh: 为 True 时跳过缓存，强制向钉钉重新获取 token。

    Returns:
        accessToken 字符串。
    """
    client_id = env("DINGDING_ID")
    client_secret = env("DINGDING_SECRET")
    if not client_id or not client_secret:
        raise DingTalkError(500, "DINGDING_ID / DINGDING_SECRET 未配置")
    cache_key = f"ding:token:{client_id}"
    r = get_redis()
    if not force_refresh:
        cached = await r.get(cache_key)
        if cached:
            return cached

    # 请求钉钉 accessToken 接口：
    # 1) 显式声明请求体是 JSON（Content-Type: application/json）；
    # 2) 请求体字段名与钉钉文档保持一致：appKey 对应 DINGDING_ID，appSecret 对应 DINGDING_SECRET。
    header = {
        "Content-Type": "application/json",
    }
    json_data = {
        "appKey": client_id,
        "appSecret": client_secret,
    }
    async with httpx.AsyncClient(timeout=15) as c:
        resp = await c.post(TOKEN_URL, json=json_data, headers=header)
    # 钉钉返回 accessToken（令牌）和 expireIn（有效秒数，默认 7200），
    # 缓存 TTL 提前 300 秒过期，避免拿到即将失效的 token。
    if resp.status_code != 200:
        raise DingTalkError(resp.status_code, f"获取 accessToken 失败: {resp.text[:200]}")
    data = resp.json()
    token = data["accessToken"]
    expire_in = int(data.get("expireIn", 7200))
    ttl = max(60, expire_in - 300)
    await r.set(cache_key, token, ex=ttl)
    logger.info("accessToken refreshed, cached ttl=%ss", ttl)
    return token


# tenacity 重试配置：
# - 仅对 _Retryable 重试（429/5xx/401 刷 token）；
# - 最多尝试 4 次；
# - 指数退避：0.5 倍起步，最小 0.5 秒、最大 4 秒；
# - reraise=True：失败后抛出原始异常而不是 RetryError。
@retry(
    retry=retry_if_exception_type(_Retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    reraise=True,
)
async def _request_once(method: str, url: str, *, json_body=None, params=None, headers=None) -> dict:
    """发起一次带鉴权的钉钉新版 OpenAPI 请求（含重试装饰器）。

    Args:
        method: HTTP 方法，如 GET / POST / PUT。
        url: 完整接口地址。
        json_body: 请求 JSON 体（dict）。
        params: URL 查询参数。
        headers: 调用方附加的请求头（例如日历幂等所需的 x-client-token）。

    Returns:
        解析后的响应 JSON；响应体为空时返回 {}。

    Raises:
        _Retryable: 429、5xx、401 时抛出，由 tenacity 触发重试。
        DingTalkError: 其余 4xx 业务错误直接抛出，不重试。
    """
    # 自动获取（或刷新）accessToken 并放入新版 OpenAPI 鉴权请求头
    token = await get_access_token()
    req_headers = {
        "x-acs-dingtalk-access-token": token,
        "Content-Type": "application/json",
    }
    if headers:
        req_headers.update(headers)
    async with httpx.AsyncClient(timeout=20) as c:
        resp = await c.request(method, url, json=json_body, params=params, headers=req_headers)
    # 限流或服务端错误：可重试
    if resp.status_code == 429 or resp.status_code >= 500:
        raise _Retryable(f"HTTP {resp.status_code}: {resp.text[:200]}")
    if resp.status_code == 401:
        # token 可能被提前失效：刷新后重试一次
        await get_access_token(force_refresh=True)
        raise _Retryable(f"HTTP 401: {resp.text[:200]}")
    # 其余 4xx：业务错误，不重试，包装为 DingTalkError
    if resp.status_code >= 400:
        try:
            body = resp.json()
        except Exception:
            body = resp.text[:500]
        raise DingTalkError(resp.status_code, str(body), body=body)
    # 部分接口（如无返回内容的操作）响应体为空，统一返回空字典
    if not resp.content:
        return {}
    return resp.json()


async def dingtalk_request(method: str, url: str, *, json_body=None, params=None, headers=None) -> dict:
    """调用钉钉新版 OpenAPI（自动带 accessToken，429/5xx 指数退避重试，不重试业务 4xx）。"""
    return await _request_once(method, url, json_body=json_body, params=params, headers=headers)
