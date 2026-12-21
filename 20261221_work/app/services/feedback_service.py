"""反馈与自学入口服务。

提交流程：
1. 参数校验（rating 只能是 up / down / correction，correction 必须带纠正内容）；
2. 写入 feedback 表：若带 task_id，则在同一 task_id + rating + correction 且 10 分钟窗口内
   已有记录时合并（返回已有 feedback_id，标记 dedup=True）；
3. 非合并的新反馈会同步写一条 kind=feedback 的长期记忆；
4. 向 Redis Stream（ding:tasks）投递 type=reflect 的反思任务，由 Worker 异步处理
   （提炼经验、生成规则并可能自动启用），因此接口快速返回。
"""

import asyncio
import logging
import uuid

from psycopg.rows import dict_row

from app.connector.redis_client import get_redis
from app.db.pool import get_pool
from app.services import memory_service, task_service

logger = logging.getLogger("feedback")

# 合法的评价取值
VALID_RATINGS = ("up", "down", "correction")
# 短时间窗口内重复反馈合并的窗口长度（秒）
DEDUP_WINDOW_SECONDS = 600  # 短时间窗口内重复反馈合并


def _submit_sync(user_id, rating, correction, task_id, msg_id, target) -> tuple[str, bool]:
    """同步落库反馈记录。

    Returns:
        (feedback_id, dedup)：dedup=True 表示命中了窗口内的重复反馈（返回已有记录 ID）。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # 仅在带 task_id 时做短时间窗口去重（按手册约定）
            if task_id:
                cur.execute(
                    """SELECT id FROM feedback
                       WHERE task_id = %s AND rating = %s
                         AND COALESCE(correction, '') = COALESCE(%s, '')
                         AND created_at > now() - (%s * interval '1 second')
                       ORDER BY created_at DESC LIMIT 1""",
                    (task_id, rating, correction, DEDUP_WINDOW_SECONDS),
                )
                row = cur.fetchone()
                if row:
                    return row["id"], True
            # 生成新反馈 ID 并插入
            fid = "fb_" + uuid.uuid4().hex[:16]
            cur.execute(
                """INSERT INTO feedback (id, user_id, task_id, msg_id, rating, correction, target)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (fid, user_id, task_id, msg_id, rating, correction, target),
            )
            return fid, False


async def submit_feedback(
    user_id: str,
    rating: str,
    correction: str | None = None,
    task_id: str | None = None,
    msg_id: str | None = None,
    target: str | None = None,
) -> dict:
    """提交用户反馈。

    Returns:
        {"feedback_id": str, "reflection_queued": True, "dedup": bool}

    Raises:
        ValueError: 参数校验失败。
    """
    # 参数清洗与校验
    user_id = (user_id or "").strip()
    rating = (rating or "").strip()
    if not user_id:
        raise ValueError("user_id 不能为空")
    if rating not in VALID_RATINGS:
        raise ValueError("rating 只能是 up | down | correction")
    correction = (correction or "").strip() or None
    if rating == "correction" and not correction:
        raise ValueError("rating=correction 时 correction 不能为空")

    # 在线程池中执行同步数据库操作
    feedback_id, dedup = await asyncio.to_thread(
        _submit_sync, user_id, rating, correction, task_id, msg_id, target
    )

    # 合并的重复反馈不再重复写记忆、不再重复投递反思任务
    if not dedup:
        # 写一条 kind=feedback 的记忆
        parts = [f"用户提交反馈（{rating}）"]
        if correction:
            parts.append(f"纠正内容：{correction}")
        if target:
            parts.append(f"对象：{target}")
        if task_id:
            parts.append(f"关联任务：{task_id}")
        try:
            await memory_service.add_memory(
                user_id=user_id,
                content="；".join(parts),
                kind="feedback",
                source=f"feedback:{feedback_id}",
                importance=0.7,
            )
        except Exception:
            # 记忆写入失败不应影响反馈提交主流程
            logger.exception("write feedback memory failed feedback_id=%s", feedback_id)

        # 只放 feedback_id 引用，交给反思任务异步处理
        try:
            await get_redis().xadd(task_service.TASK_STREAM, {"type": "reflect", "feedback_id": feedback_id})
        except Exception:
            logger.exception("enqueue reflect task failed feedback_id=%s", feedback_id)

    return {"feedback_id": feedback_id, "reflection_queued": True, "dedup": dedup}


def _get_feedback_sync(feedback_id: str) -> dict | None:
    """同步按 ID 查询反馈记录，供反思任务使用。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM feedback WHERE id = %s", (feedback_id,))
            return cur.fetchone()


async def get_feedback(feedback_id: str) -> dict | None:
    """异步按 ID 查询反馈记录；不存在返回 None。"""
    return await asyncio.to_thread(_get_feedback_sync, feedback_id)
