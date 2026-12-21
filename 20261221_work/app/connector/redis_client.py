"""Redis 异步客户端（懒加载单例）。

全项目统一通过 get_redis() 获取同一个连接池实例，
用于：accessToken 缓存、用户 unionId/部门缓存、待确认操作、任务队列（Stream）与 Pub/Sub。
"""

import redis.asyncio as redis

from app.config import env

# 模块级单例，首次调用 get_redis() 时创建
_client: redis.Redis | None = None


def get_redis() -> redis.Redis:
    """获取 Redis 异步客户端单例。

    配置项：
    - REDIS_URL：Redis 连接串，默认 redis://localhost:6379/0；
    - decode_responses=True：自动把返回的 bytes 解码为 str，业务层无需手动 decode；
    - socket_timeout=5：普通命令 5 秒超时。

    注意：需要执行阻塞式 XREADGROUP（block=5000）的 Worker 不要使用本客户端，
    Worker 在 consumer.main() 中单独创建 socket_timeout=None 的连接。
    """
    global _client
    if _client is None:
        _client = redis.from_url(
            env("REDIS_URL", "redis://localhost:6379/0"),
            decode_responses=True,
            socket_timeout=5,
        )
    return _client
