"""长任务队列与状态管理服务。

任务生命周期：
    queued -> running -> succeeded / failed / cancelled

关键设计：
- Redis Stream（ding:tasks）只存放 task_id 引用，任务详情保存在 PostgreSQL tasks 表；
- 提交任务时写入 tasks 表并 XADD 到队列；重复提交通过 idempotency_key 去重；
- Worker 侧通过 mark_running 以原子条件更新（WHERE status='queued'）抢占任务，
  防止重复投递导致同一任务被执行多次；
- 执行失败时 bump_retry 累加重试计数并重新入队；超过阈值由 Worker 写入死信队列 TASK_DLQ；
- 进度通过 Redis Pub/Sub（PROGRESS_CHANNEL）广播，取消通过 CANCEL_CHANNEL 广播 + 数据库标记。
"""

import asyncio
import json
import logging
import uuid
from datetime import datetime

import psycopg.errors
from psycopg.rows import dict_row

from app.connector.redis_client import get_redis
from app.db.pool import get_pool

logger = logging.getLogger("task")

# 任务 Redis Stream 名称（与 Worker 消费端约定一致）
TASK_STREAM = "ding:tasks"
# 死信队列 Stream 名称
TASK_DLQ = "ding:tasks:dlq"
# 消费者组名称
GROUP = "agent-workers"
# 任务进度广播频道
PROGRESS_CHANNEL = "ding:pubsub:progress"
# 任务取消广播频道
CANCEL_CHANNEL = "ding:pubsub:cancel"


def _iso(v):
    """把 datetime 转为 ISO 字符串，其他类型原样返回（用于 JSON 序列化）。"""
    return v.isoformat() if isinstance(v, datetime) else v


def _public_task(row: dict) -> dict:
    """把 tasks 表行转换为对外输出的任务字典（对 GET /tasks/{id} 与反馈反思可见）。"""
    return {
        "task_id": row["id"],
        "conversation_id": row.get("conversation_id"),
        "user_id": row.get("user_id"),
        "instruction": row.get("instruction"),
        "status": row.get("status"),
        "progress": row.get("progress"),
        "steps": row.get("steps") or [],
        "result": row.get("result"),
        "error": row.get("error"),
        "cancel_requested": bool(row.get("cancel_requested")),
        "retry_count": row.get("retry_count") or 0,
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
        "started_at": _iso(row.get("started_at")),
        "finished_at": _iso(row.get("finished_at")),
    }


def _create_sync(task_id, conversation_id, user_id, instruction, context, idempotency_key) -> dict:
    """同步创建任务记录，处理幂等键与并发唯一冲突。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            # 1) 幂等键已存在：直接返回已有任务
            if idempotency_key:
                cur.execute("SELECT id, status FROM tasks WHERE idempotency_key=%s", (idempotency_key,))
                row = cur.fetchone()
                if row:
                    return {"task_id": row["id"], "status": row["status"], "dedup": True}
            try:
                cur.execute(
                    """INSERT INTO tasks (id, conversation_id, user_id, instruction, status, progress,
                                          steps, context, idempotency_key)
                       VALUES (%s, %s, %s, %s, 'queued', 0, '[]'::jsonb, %s::jsonb, %s)""",
                    (task_id, conversation_id, user_id, instruction,
                     json.dumps(context or {}, ensure_ascii=False), idempotency_key),
                )
            except psycopg.errors.UniqueViolation:
                # 2) 并发提交相同幂等键：回滚后重新查出已存在的任务返回
                conn.rollback()
                cur.execute("SELECT id, status FROM tasks WHERE idempotency_key=%s", (idempotency_key,))
                row = cur.fetchone()
                return {"task_id": row["id"], "status": row["status"], "dedup": True}
            return {"task_id": task_id, "status": "queued", "dedup": False}


async def create_task(
    conversation_id: str,
    user_id: str,
    instruction: str,
    context: dict | None = None,
    priority: int | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """提交长任务：落库后投递到 Redis Stream。

    Args:
        conversation_id: 来源会话 ID。
        user_id: 发起用户 userId。
        instruction: 任务指令。
        context: 任务上下文（session_webhook、is_group、task_type、steps 等）。
        priority: 优先级；非空时写入 context.priority。
        idempotency_key: 幂等键（来自 Idempotency-Key 请求头）。

    Returns:
        {"task_id": str, "status": str, "dedup": bool}

    Raises:
        ValueError: 必填参数缺失。
    """
    conversation_id = (conversation_id or "").strip()
    user_id = (user_id or "").strip()
    instruction = (instruction or "").strip()
    if not conversation_id:
        raise ValueError("conversation_id 不能为空")
    if not user_id:
        raise ValueError("user_id 不能为空")
    if not instruction:
        raise ValueError("instruction 不能为空")

    # 任务 ID 格式：tsk_ + 16 位十六进制
    task_id = "tsk_" + uuid.uuid4().hex[:16]
    ctx = dict(context or {})
    if priority is not None:
        ctx.setdefault("priority", priority)
    res = await asyncio.to_thread(
        _create_sync, task_id, conversation_id, user_id, instruction, ctx, idempotency_key
    )
    if not res["dedup"]:
        # 队列只放 task_id 引用，避免消息体过大；Worker 按需回表读取
        await get_redis().xadd(TASK_STREAM, {"task_id": res["task_id"], "type": "task"})
        # 若提供了 session_webhook，先即时回复“已受理”
        webhook = ctx.get("session_webhook")
        if webhook:
            try:
                from app.dingtalk import messaging
                await messaging.reply_webhook(webhook, f"已受理，任务号 {res['task_id']}，完成后会通知你。")
            except Exception:
                logger.exception("accepted reply failed task=%s", res["task_id"])
    return res


def _get_task_sync(task_id: str) -> dict | None:
    """同步查询任务并转换为对外字典；不存在返回 None。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            row = cur.fetchone()
            return _public_task(row) if row else None


async def get_task(task_id: str) -> dict | None:
    """异步查询任务状态与结果。"""
    return await asyncio.to_thread(_get_task_sync, task_id)


def _cancel_sync(task_id: str) -> dict:
    """同步标记任务取消请求。

    只有 queued / running 状态的任务可取消：置 cancel_requested = true，
    Worker 在每一步开始前检查该标记并终止执行。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """UPDATE tasks SET cancel_requested = true, updated_at = now()
                   WHERE id = %s AND status IN ('queued', 'running')
                   RETURNING id, status""",
                (task_id,),
            )
            row = cur.fetchone()
            if row:
                return {"found": True, "cancellable": True, "status": row["status"]}
            # 不可取消：可能是已结束，也可能是任务不存在（区分两种返回）
            cur.execute("SELECT id, status FROM tasks WHERE id = %s", (task_id,))
            row = cur.fetchone()
            if not row:
                return {"found": False}
            return {"found": True, "cancellable": False, "status": row["status"]}


async def request_cancel(task_id: str) -> dict:
    """请求取消任务并广播取消消息。

    Raises:
        KeyError: 任务不存在。
        ValueError: 任务已结束，无法取消。
    """
    res = await asyncio.to_thread(_cancel_sync, task_id)
    if not res["found"]:
        raise KeyError(task_id)
    if not res["cancellable"]:
        raise ValueError(f"任务已结束（{res['status']}），无法取消")
    # 广播取消事件（失败不影响取消标记已落库）
    try:
        await get_redis().publish(CANCEL_CHANNEL, json.dumps({"task_id": task_id, "action": "cancel"}))
    except Exception:
        logger.exception("publish cancel failed task=%s", task_id)
    return {"task_id": task_id, "status": res["status"], "cancel_requested": True}


# ---------- Worker 侧状态更新 ----------

def _get_task_row_sync(task_id: str) -> dict | None:
    """同步查询任务原始表行（不做字段裁剪），供 Worker/反思任务使用。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT * FROM tasks WHERE id = %s", (task_id,))
            return cur.fetchone()


async def get_task_row(task_id: str) -> dict | None:
    """异步查询任务原始表行。"""
    return await asyncio.to_thread(_get_task_row_sync, task_id)


def _mark_running_sync(task_id: str) -> dict | None:
    """同步把 queued 任务原子地切换为 running。

    WHERE 条件保证同一个任务只会被成功抢占一次：
    重复投递或已被处理的任务返回 None，Worker 可据此跳过。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """UPDATE tasks
                   SET status = 'running', progress = 0, steps = '[]'::jsonb, error = NULL,
                       started_at = now(), updated_at = now()
                   WHERE id = %s AND status = 'queued'
                   RETURNING *""",
                (task_id,),
            )
            return cur.fetchone()


async def mark_running(task_id: str) -> dict | None:
    """原子抢占任务并置为 running；抢占失败（非 queued）返回 None。"""
    return await asyncio.to_thread(_mark_running_sync, task_id)


def _update_steps_sync(task_id, steps, progress):
    """同步更新任务步骤列表与进度。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE tasks SET steps = %s::jsonb, progress = %s, updated_at = now() WHERE id = %s",
                (json.dumps(steps, ensure_ascii=False), int(progress), task_id),
            )


async def update_steps(task_id: str, steps: list, progress: int) -> None:
    """异步更新任务步骤与进度。"""
    await asyncio.to_thread(_update_steps_sync, task_id, steps, progress)


def _is_cancel_requested_sync(task_id: str) -> bool:
    """同步查询任务是否已被请求取消。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT cancel_requested FROM tasks WHERE id = %s", (task_id,))
            row = cur.fetchone()
            return bool(row and row[0])


async def is_cancel_requested(task_id: str) -> bool:
    """异步查询任务是否已被请求取消。"""
    return await asyncio.to_thread(_is_cancel_requested_sync, task_id)


def _finish_sync(task_id, status, result, error, progress, steps):
    """同步写入任务终态（动态拼接需要更新的字段）。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            sets = ["status = %s", "error = %s", "updated_at = now()", "finished_at = now()"]
            params: list = [status, error]
            if result is not None:
                sets.append("result = %s::jsonb")
                params.append(json.dumps(result, ensure_ascii=False))
            if progress is not None:
                sets.append("progress = %s")
                params.append(int(progress))
            if steps is not None:
                sets.append("steps = %s::jsonb")
                params.append(json.dumps(steps, ensure_ascii=False))
            params.append(task_id)
            cur.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id = %s", params)


async def finish_task(task_id: str, status: str, result=None, error=None, progress=None, steps=None) -> None:
    """结束任务：写入终态（succeeded/failed/cancelled）及可选的结果、错误、进度、步骤。"""
    await asyncio.to_thread(_finish_sync, task_id, status, result, error, progress, steps)


def _bump_retry_sync(task_id: str, error: str) -> int | None:
    """同步累加重试次数并把任务状态重置为 queued（等待重新入队）。

    Returns:
        新的 retry_count；任务不存在返回 None。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE tasks
                   SET retry_count = COALESCE(retry_count, 0) + 1, status = 'queued',
                       error = %s, updated_at = now()
                   WHERE id = %s
                   RETURNING retry_count""",
                (error, task_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row else None


async def bump_retry(task_id: str, error: str) -> int | None:
    """异步累加任务重试次数并返回新的 retry_count。"""
    return await asyncio.to_thread(_bump_retry_sync, task_id, error)


async def publish_progress(task_id: str, status: str, progress: int, steps=None, error=None) -> None:
    """向 Redis Pub/Sub 频道广播任务进度事件（供前端/调用方订阅；失败仅记录日志）。"""
    payload = {"task_id": task_id, "status": status, "progress": int(progress)}
    if steps is not None:
        payload["steps"] = steps
    if error:
        payload["error"] = error
    try:
        await get_redis().publish(PROGRESS_CHANNEL, json.dumps(payload, ensure_ascii=False))
    except Exception:
        logger.exception("publish progress failed task=%s", task_id)
