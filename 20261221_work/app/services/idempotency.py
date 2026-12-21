"""幂等结果存储服务。

把外部写操作（日程/待办/审批）的成功结果以 JSON 写入 PostgreSQL idempotency 表，
相同幂等键再次调用时直接返回缓存结果，避免向钉钉重复创建数据。

说明：
- key 为 None 或空字符串时不启用幂等，读写均直接返回；
- 所有数据库操作都是同步的，通过 asyncio.to_thread 放到线程池执行。
"""

import asyncio
import json

from app.db.pool import get_pool


def _get_sync(key: str):
    """同步查询幂等结果：返回数据库中保存的 JSONB 结果（psycopg 自动反序列化为 Python 对象），不存在返回 None。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT result FROM idempotency WHERE key = %s", (key,))
            row = cur.fetchone()
            return row[0] if row else None


def _save_sync(key: str, service: str, result: dict):
    """同步写入幂等结果；key 冲突时忽略（ON CONFLICT DO NOTHING），保留首次结果。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO idempotency (key, service, result)
                   VALUES (%s, %s, %s::jsonb)
                   ON CONFLICT (key) DO NOTHING""",
                (key, service, json.dumps(result, ensure_ascii=False)),
            )


async def get_idempotent_result(key: str | None):
    """异步读取幂等结果；key 为空时返回 None。"""
    if not key:
        return None
    return await asyncio.to_thread(_get_sync, key)


async def save_idempotent_result(key: str | None, service: str, result: dict):
    """异步保存幂等结果；key 为空时不做任何事。"""
    if not key:
        return
    await asyncio.to_thread(_save_sync, key, service, result)
