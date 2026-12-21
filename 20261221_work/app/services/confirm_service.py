"""待确认操作服务（Human-in-the-loop 确认机制）。

背景：
Agent 的写操作（创建日程/待办、发起审批）不会立即执行，而是先登记到 Redis，
用户在会话中回复“确认”后才真正调用钉钉；回复“取消”或发送其他内容则放弃本次操作。

存储设计：
- 每个会话只保留一条待确认操作：key = ding:confirm:{conversation_id}；
- TTL 30 分钟，过期自动清理；
- 使用 GETDEL 原子读取并删除，保证重复“确认”只执行一次。

上下文传递：
使用 contextvars 在工作协程内传递当前会话的 conversation_id / user_id，
避免在工具函数签名中显式传递会话信息（由 Worker 在调用 Agent 前后设置/重置）。
"""

import contextvars
import json
import logging
import time
import uuid

from app.connector.redis_client import get_redis

logger = logging.getLogger("confirm")

# 待确认操作的过期时间：30 分钟
CONFIRM_TTL_SECONDS = 30 * 60

# 当前正在处理的消息上下文（conversation_id / user_id），由 Worker 在调用 Agent 前后设置
_agent_ctx: contextvars.ContextVar[dict | None] = contextvars.ContextVar("agent_ctx", default=None)


def set_current_context(conversation_id: str, user_id: str):
    """设置当前异步上下文中的会话信息，返回 contextvars token 供 reset 使用。"""
    return _agent_ctx.set({"conversation_id": conversation_id, "user_id": user_id})


def reset_current_context(token):
    """恢复上下文到 set_current_context 之前的状态（必须与 set 配对使用）。"""
    _agent_ctx.reset(token)


def get_current_context() -> dict:
    """获取当前上下文中的会话信息；未设置时返回空字典。"""
    return _agent_ctx.get() or {}


def _key(conversation_id: str) -> str:
    """生成待确认操作在 Redis 中的 key。"""
    return f"ding:confirm:{conversation_id}"


async def propose_action(action_type: str, args: dict) -> dict:
    """把待执行的写操作登记到 Redis（ding:confirm:{conversation_id}，TTL 30 分钟）。

    Args:
        action_type: 操作类型：create_calendar_event / create_todo / start_approval。
        args: 操作参数（工具调用时收集的原始参数）。

    Returns:
        登记后的操作字典（含 action_id 等）。

    Raises:
        RuntimeError: 当前没有会话上下文（无法确定写到哪个会话）。
    """
    ctx = get_current_context()
    conversation_id = ctx.get("conversation_id") or ""
    if not conversation_id:
        raise RuntimeError("缺少会话上下文，无法登记待确认操作")
    action = {
        "action_id": "act_" + uuid.uuid4().hex[:12],   # 操作唯一标识，用于日志追踪
        "action_type": action_type,                     # 操作类型
        "args": args,                                   # 操作参数
        "user_id": ctx.get("user_id") or args.get("user_id"),  # 发起用户
        "conversation_id": conversation_id,             # 所属会话
        "created_at": int(time.time()),                 # 登记时间（Unix 秒）
    }
    # 每个会话只保留最新一条待确认操作（后登记的覆盖先前的）
    await get_redis().set(
        _key(conversation_id),
        json.dumps(action, ensure_ascii=False),
        ex=CONFIRM_TTL_SECONDS,
    )
    logger.info("pending action registered conversation=%s type=%s action_id=%s",
                conversation_id, action_type, action["action_id"])
    return action


async def get_pending(conversation_id: str) -> dict | None:
    """读取当前会话是否有待确认操作；没有或数据损坏时返回 None（数据损坏时也保留原键直到过期）。"""
    raw = await get_redis().get(_key(conversation_id))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


async def pop_pending(conversation_id: str) -> dict | None:
    """原子读取并删除（GETDEL），保证重复确认只生效一次。"""
    raw = await get_redis().getdel(_key(conversation_id))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


async def clear_pending(conversation_id: str) -> None:
    """清除当前会话的待确认操作（用户回复“取消”或发送了新内容时调用）。"""
    await get_redis().delete(_key(conversation_id))
