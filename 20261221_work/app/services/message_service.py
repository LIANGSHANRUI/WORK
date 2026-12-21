"""会话消息落库与查询服务。

用于记录机器人收发的消息，并通过 GET /im/conversations/{id}/messages 对外提供分页查询。
分页采用自增主键游标（after_id）：按 id 升序返回，多查 1 条判断 has_more。
"""

import asyncio

from psycopg.rows import dict_row

from app.db.pool import get_pool


def _save_message_sync(msg_id, conversation_id, content, sender_staff_id, sender_union_id, direction) -> None:
    """同步写入一条消息；msg_id 冲突时忽略（ON CONFLICT DO NOTHING），保证幂等。"""
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO messages
                       (msg_id, conversation_id, sender_staff_id, sender_union_id, content, direction)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (msg_id) DO NOTHING""",
                (msg_id, conversation_id, sender_staff_id, sender_union_id, content, direction),
            )


async def save_message(
    msg_id: str,
    conversation_id: str,
    content: str,
    sender_staff_id: str | None = None,
    sender_union_id: str | None = None,
    direction: str = "in",
) -> None:
    """异步保存一条会话消息。

    Args:
        msg_id: 消息唯一 ID（入站为钉钉 msgId，出站形如 out:uuid）。
        conversation_id: 会话 ID。
        content: 消息文本。
        sender_staff_id: 发送人 userId（出站消息为空）。
        sender_union_id: 发送人 unionId（可选）。
        direction: 消息方向："in" 入站 / "out" 出站。
    """
    await asyncio.to_thread(
        _save_message_sync, msg_id, conversation_id, content,
        sender_staff_id, sender_union_id, direction,
    )


def _list_messages_sync(conversation_id: str, limit: int, after_id: int) -> dict:
    """同步查询会话消息列表（游标分页）。

    多查一条（limit + 1）用于判断是否还有更多数据。
    """
    pool = get_pool()
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """SELECT id, msg_id, conversation_id, sender_staff_id, sender_union_id,
                          content, direction, created_at
                   FROM messages
                   WHERE conversation_id = %s AND id > %s
                   ORDER BY id ASC
                   LIMIT %s""",
                (conversation_id, after_id, limit + 1),
            )
            rows = cur.fetchall()
    has_more = len(rows) > limit
    rows = rows[:limit]
    items = [
        {
            "id": r["id"],
            "msg_id": r["msg_id"],
            "direction": r["direction"],
            "sender_staff_id": r["sender_staff_id"],
            "sender_union_id": r["sender_union_id"],
            "content": r["content"],
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]
    # next_after_id：本页最后一条的 id，下一轮查询作为 after_id 传入
    return {
        "items": items,
        "has_more": has_more,
        "next_after_id": items[-1]["id"] if items else after_id,
    }


async def list_messages(
    conversation_id: str,
    limit: int = 50,
    after_id: int = 0,
) -> dict:
    """异步分页查询会话消息。

    Args:
        conversation_id: 会话 ID。
        limit: 每页条数，会被限制在 1~200。
        after_id: 游标，仅返回 id > after_id 的消息；首次查询传 0。

    Returns:
        {"items": [...], "has_more": bool, "next_after_id": int}
    """
    limit = max(1, min(200, int(limit or 50)))
    after_id = max(0, int(after_id or 0))
    return await asyncio.to_thread(_list_messages_sync, conversation_id, limit, after_id)
