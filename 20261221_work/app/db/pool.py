"""PostgreSQL 同步连接池（懒加载单例）。

说明：
- 业务层（FastAPI 路由、Worker）均通过 asyncio.to_thread 把同步数据库操作放到线程池执行，
  避免阻塞事件循环；
- 连接池在首次调用 get_pool() 时创建，若已关闭（例如测试或异常重建场景）会自动重新创建。
"""

from psycopg_pool import ConnectionPool

from app.config import env

# 模块级单例连接池
_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    """懒加载 Postgres 同步连接池（DATABASE_URL 来自 .env）。

    Windows 下 uvicorn 使用 ProactorEventLoop，psycopg 异步连接不支持该事件循环，
    因此统一用同步连接池，业务层通过 asyncio.to_thread 调用。

    配置项：
    - DATABASE_URL：数据库连接串，默认 postgresql://agent:agent@localhost:5432/dingagent；
    - min_size=1 / max_size=10：连接池上下限；
    - open=True：创建后立即建立最小连接数。
    """
    global _pool
    if _pool is None or _pool.closed:
        _pool = ConnectionPool(
            conninfo=env("DATABASE_URL", "postgresql://agent:agent@localhost:5432/dingagent"),
            min_size=1,
            max_size=10,
            open=True,
        )
    return _pool
