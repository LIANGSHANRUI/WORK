"""钉钉消息与长任务 Worker 主入口。

启动方式：
    uv run python -m app.worker.consumer

后台并发运行两个 Redis Stream 消费循环：
1. inbound_loop：消费 ding:inbound 中的钉钉入站消息，完成消息落库、确认/取消文字处理、
   调用办公 Agent 生成回复并通过 sessionWebhook 被动回复；
2. task_loop：消费 ding:tasks 中的长任务与反思任务：
   - type=task：按 task_id 回表并调用 task_runner.execute_task 执行长任务；
   - type=reflect：异步启动 reflection.process_reflect 进行反馈反思（不阻塞任务消费）。

可靠性机制：
- 使用消费者组（XREADGROUP）逐条消费，处理成功后 XACK；
- 处理失败不 ACK，消息留在 pending 列表，由定时 XAUTOCLAIM 回收（reclaim_pending / reclaim_task_pending）；
- 长任务失败时按 TASK_MAX_RETRIES 重新入队，超过阈值进入死信队列 ding:tasks:dlq 并置 failed。

注意：redis-py 8.x 默认 socket_timeout=5s 会打断 block=5000 的 XREADGROUP，
因此 main() 中单独创建 socket_timeout=None 的连接。
"""

import asyncio
import logging
import os
import time
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
import redis.asyncio as redis

from app.agent.office_agent import get_office_agent
from app.config import ROOT
from app.dingtalk import messaging
from app.services import action_service, confirm_service, message_service, policy_service, task_service
from app.worker import reflection, task_runner

# 确保以模块方式单独启动时也能加载项目根目录的 .env
load_dotenv(ROOT / ".env")

logger = logging.getLogger("worker")
# Worker 作为独立进程运行，这里配置全局日志格式（含时间、模块名、行号）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)-8s %(levelname)-8s %(message)s [%(filename)s:%(lineno)d]",
)

# 入站消息 Stream 与消费者组
INBOUND_STREAM = "ding:inbound"
GROUP = "agent-workers"
# 必须大于单条消息最长处理时间（Agent 多轮工具调用），防止误回收正在处理的消息
RECLAIM_IDLE_MS = int(os.getenv("WORKER_RECLAIM_IDLE_MS", "300000"))
# 两次 pending 回收检查之间的间隔（秒）
RECLAIM_INTERVAL_SECONDS = 5

# 长任务相关配置复用 task_service 中的常量
TASK_STREAM = task_service.TASK_STREAM
TASK_DLQ = task_service.TASK_DLQ
TASK_GROUP = task_service.GROUP
# 长任务最大重试次数，超过后进入死信队列
TASK_MAX_RETRIES = int(os.getenv("TASK_MAX_RETRIES", "3"))
# 长任务 pending 消息的空闲回收阈值（毫秒），长任务耗时较长所以比入站消息更大
TASK_RECLAIM_IDLE_MS = int(os.getenv("TASK_RECLAIM_IDLE_MS", "600000"))

# 用户回复这些词视为“确认执行”待确认操作（匹配前会转小写并去除标点）
CONFIRM_TEXTS = {"确认", "确认执行", "确定", "是的", "是", "同意", "好", "好的", "ok", "yes"}
# 用户回复这些词视为“取消”待确认操作
CANCEL_TEXTS = {"取消", "取消操作", "放弃", "不用了", "算了", "否", "no", "cancel"}

# 反思任务（含回归评估，耗时较长）放到后台并发执行，避免阻塞普通长任务
# 该集合持有 task 引用，防止任务在运行中被垃圾回收
_bg_tasks: set = set()


def _spawn_reflect(feedback_id: str) -> None:
    """在后台启动反思任务并注册完成回调。

    回调负责：
    - 从 _bg_tasks 中移除已完成任务，避免集合无限增长；
    - 记录未捕获异常日志（任务被取消时忽略）。
    """
    task = asyncio.create_task(reflection.process_reflect(feedback_id))
    _bg_tasks.add(task)

    def _done(t):
        _bg_tasks.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc:
            logger.error("reflect task error feedback_id=%s: %r", feedback_id, exc)

    task.add_done_callback(_done)


def _norm_confirm_text(text: str) -> str:
    """规范化用户确认/取消文本：去首尾空白、转小写、去掉末尾标点。"""
    return (text or "").strip().lower().rstrip("。.!！?？~ ").strip()


def _now_shanghai_str() -> str:
    """返回当前北京时间字符串，格式如 "2026-12-25 15:00 星期五"，注入到 Agent 消息开头。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return f"{now.strftime('%Y-%m-%d %H:%M')} {weekdays[now.weekday()]}"


def _extract_text(content) -> str:
    """从 LangChain 消息 content 中提取纯文本。

    兼容两种格式：
    - 字符串：直接返回；
    - 内容块列表：拼接所有 type=text 的块文本（以及纯字符串块）。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content or "")


async def _save_outbound(conversation_id: str, answer: str):
    """把机器人出站回复落库到 messages 表（失败仅记录日志，不影响回复主流程）。"""
    try:
        await message_service.save_message(
            msg_id=f"out:{uuid.uuid4().hex}",
            conversation_id=conversation_id,
            content=answer,
            sender_staff_id=None,
            direction="out",
        )
    except Exception:
        logger.exception("save outbound message failed")


async def handle_inbound(fields):
    """处理一条入站消息（Redis Stream 字段字典）。

    处理流程：
    1. 校验 session_webhook 非空；
    2. 入站消息落库；
    3. 若有待确认操作：识别用户的“确认/取消”文字：
       - 确认：原子取出并执行操作，回复执行结果；
       - 取消：清除待确认操作并回复已取消；
       - 其他内容：丢弃待确认操作，按新消息正常处理；
       若没有待确认操作但用户只回复了确认/取消词，给出确定性提示并返回；
    4. 正常调用 Agent：注入当前用户、当前时间与生效规则，执行后提取回复文本；
    5. 通过 sessionWebhook 回复用户并把出站消息落库。

    Args:
        fields: Stream 消息字段，包含 text、sender_staff_id、conversation_id、
                session_webhook、msg_id、sender_union_id 等。

    Raises:
        ValueError: session_webhook 为空（消息不会被 ACK，等待后续回收）。
    """
    text = fields.get("text", "")
    user_id = fields.get("sender_staff_id", "")
    conversation_id = fields.get("conversation_id", "")
    webhook = fields.get("session_webhook", "")
    if not webhook:
        raise ValueError("session_webhook 为空")

    # 入站消息落库（msg_id 唯一约束保证重复消息不会重复插入）
    try:
        await message_service.save_message(
            msg_id=fields.get("msg_id") or f"in:{uuid.uuid4().hex}",
            conversation_id=conversation_id,
            content=text,
            sender_staff_id=user_id,
            sender_union_id=fields.get("sender_union_id") or None,
            direction="in",
        )
    except Exception:
        logger.exception("save inbound message failed")

    # 1) 文字确认：有待确认操作时，下一条消息只认“确认/取消”
    pending = await confirm_service.get_pending(conversation_id) if conversation_id else None
    if pending:
        norm = _norm_confirm_text(text)
        if norm in CONFIRM_TEXTS:
            # GETDEL 原子取出，确保同一操作只执行一次
            action = await confirm_service.pop_pending(conversation_id)
            if action:
                logger.info("user confirmed action_id=%s type=%s", action.get("action_id"), action.get("action_type"))
                # 真正执行钉钉写操作并回复结果
                answer = await action_service.execute_action(action["action_type"], action.get("args") or {})
                await messaging.reply_webhook(webhook, answer)
                await _save_outbound(conversation_id, answer)
                return
        elif norm in CANCEL_TEXTS:
            # 用户取消：清除待确认操作
            await confirm_service.clear_pending(conversation_id)
            answer = "已取消该操作。"
            await messaging.reply_webhook(webhook, answer)
            await _save_outbound(conversation_id, answer)
            return
        else:
            # 用户发了新的内容：丢弃过期的待确认操作，按新消息正常处理（不 return，继续往下调用 Agent）
            await confirm_service.clear_pending(conversation_id)
    elif _norm_confirm_text(text) in (CONFIRM_TEXTS | CANCEL_TEXTS):
        # 没有待确认操作时的“确认/取消”：确定性回复，避免模型误以为已执行
        answer = "当前没有待确认的操作（可能已执行、已取消或已过期）。"
        await messaging.reply_webhook(webhook, answer)
        await _save_outbound(conversation_id, answer)
        return

    # 2) 正常调用 Agent（注入该用户生效的规则）
    agent = get_office_agent()
    # 设置上下文变量，供工具（如 propose_action）获取当前会话与用户
    token = confirm_service.set_current_context(conversation_id, user_id)
    try:
        now_str = _now_shanghai_str()
        # 在用户消息前拼接身份与时间信息（Agent 提示词约定依赖该格式）
        content = f"[当前用户 user_id={user_id}，当前时间 {now_str}（Asia/Shanghai）]\n"
        try:
            active_rules = await policy_service.list_active_rules(user_id)
        except Exception:
            # 规则加载失败不阻塞对话，按无规则处理
            logger.exception("load active rules failed user_id=%s", user_id)
            active_rules = []
        if active_rules:
            # 把生效规则以清单形式注入提示词
            content += "[已生效规则（必须遵守）]\n" + "\n".join(f"- {r['rule']}" for r in active_rules) + "\n"
        content += text
        # 以 conversation_id:user_id 作为会话线程 ID，保持多轮上下文；限制最大工具调用轮数
        res = await agent.ainvoke(
            {"messages": [HumanMessage(content=content)]},
            config={"configurable": {"thread_id": f"{conversation_id}:{user_id}"}, "recursion_limit": 40},
        )
        answer = _extract_text(res["messages"][-1].content)
    except Exception:
        # Agent 调用失败：记录堆栈并回复兜底话术
        logger.exception("agent invoke failed")
        answer = "抱歉，处理消息时出错，请稍后再试。"
    finally:
        # 无论成功失败都必须恢复上下文，避免污染后续协程
        confirm_service.reset_current_context(token)

    await messaging.reply_webhook(webhook, answer)
    await _save_outbound(conversation_id, answer)


async def process_entry(r, entry_id, fields):
    """处理单条入站 Stream 消息：成功则 XACK，失败不 ACK 留待自动回收。"""
    try:
        await handle_inbound(fields)
        await r.xack(INBOUND_STREAM, GROUP, entry_id)
        logger.info("handled entry=%s msg_id=%s", entry_id, fields.get("msg_id"))
    except Exception as e:
        # 不 ACK，留在 pending，供后续 XAUTOCLAIM 恢复
        logger.exception("handle failed %s: %s", entry_id, e)


async def reclaim_pending(r, consumer) -> int:
    """把其他（已崩溃的）消费者名下的 pending 消息转给当前 Worker 处理。

    使用 XAUTOCLAIM 循环扫描 pending 列表，只回收空闲时间超过 RECLAIM_IDLE_MS 的消息；
    已被删除的消息（fields 为 None）直接 ACK 清理。

    Returns:
        本次回收并处理的条目数量。
    """
    reclaimed = 0
    start_id = "0-0"
    while True:
        res = await r.xautoclaim(
            INBOUND_STREAM, GROUP, consumer,
            min_idle_time=RECLAIM_IDLE_MS, start_id=start_id, count=10,
        )
        next_id, entries = res[0], res[1]
        for entry_id, fields in entries:
            if fields is None:  # 已被删除的消息
                await r.xack(INBOUND_STREAM, GROUP, entry_id)
                continue
            logger.info("reclaimed pending entry=%s msg_id=%s", entry_id, fields.get("msg_id"))
            await process_entry(r, entry_id, fields)
            reclaimed += 1
        # 游标回到 0-0 或没有更多条目时结束扫描
        if next_id in ("0-0", b"0-0") or not entries:
            break
        start_id = next_id
    return reclaimed


async def inbound_loop(r):
    """入站消息消费主循环。

    - 启动时创建消费者组（已存在则忽略 BUSYGROUP 错误）；
    - 周期性检查并回收超时 pending 消息；
    - 阻塞读取新消息（count=1，block=5000ms）并逐条处理。
    """
    consumer = f"worker-{os.getpid()}"
    try:
        await r.xgroup_create(INBOUND_STREAM, GROUP, id="0", mkstream=True)
    except Exception as e:
        if "BUSYGROUP" not in str(e):
            raise
    logger.info("inbound consumer started consumer=%s stream=%s group=%s", consumer, INBOUND_STREAM, GROUP)
    last_reclaim = time.monotonic()
    while True:
        # 定时回收 pending 消息（避免每个循环都扫描）
        if time.monotonic() - last_reclaim >= RECLAIM_INTERVAL_SECONDS:
            try:
                n = await reclaim_pending(r, consumer)
                if n:
                    logger.info("reclaimed %d pending entries", n)
            except Exception as e:
                logger.exception("reclaim failed: %s", e)
            last_reclaim = time.monotonic()
        msgs = await r.xreadgroup(GROUP, consumer, {INBOUND_STREAM: ">"}, count=1, block=5000)
        for _, entries in msgs or []:
            for msg_id, fields in entries:
                await process_entry(r, msg_id, fields)


# ---------- 长任务队列 ----------

async def process_task_entry(r, entry_id, fields):
    """处理单条长任务 Stream 消息。

    消息类型：
    - type=reflect：启动后台反思任务后立即 ACK；
    - type=task（默认）：回表检查任务存在且未结束，再交给 task_runner 执行。

    失败处理：
    - 累加重试计数，未超过 TASK_MAX_RETRIES 时重新 XADD 入队；
    - 超过阈值则写入死信队列，任务置 failed 并广播失败进度。
    """
    task_id = fields.get("task_id") or ""
    entry_type = fields.get("type") or "task"
    try:
        if entry_type == "reflect":
            # 反思任务耗时较长：后台并发执行，不占用任务消费循环
            feedback_id = fields.get("feedback_id") or ""
            logger.info("reflect task scheduled feedback_id=%s", feedback_id)
            _spawn_reflect(feedback_id)
            await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
            return
        row = await task_service.get_task_row(task_id)
        if row is None:
            # 任务不存在（可能已被清理）：ACK 并丢弃
            logger.warning("task %s not found, ack and drop", task_id)
            await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
            return
        if row.get("status") in ("succeeded", "failed", "cancelled"):
            # 已处于终态：无需重复执行，直接 ACK
            await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
            return
        await task_runner.execute_task(task_id)
        await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
        logger.info("task entry handled entry=%s task_id=%s", entry_id, task_id)
    except Exception as e:
        logger.exception("task %s failed: %s", task_id, e)
        try:
            # 失败重试：未超过上限重新入队，否则进入死信队列
            retries = await task_service.bump_retry(task_id, str(e)[:500]) if task_id else None
            if retries is not None and retries <= TASK_MAX_RETRIES:
                await r.xadd(TASK_STREAM, {"task_id": task_id, "type": "task"})
                await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
                logger.info("task %s requeued retry=%s", task_id, retries)
            else:
                await r.xadd(TASK_DLQ, {"task_id": task_id, "error": str(e)[:500]})
                await task_service.finish_task(task_id, "failed", error=str(e)[:1000])
                await task_service.publish_progress(task_id, "failed", 0, error=str(e)[:200])
                await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
                logger.error("task %s moved to DLQ", task_id)
        except Exception:
            # 失败处理本身异常：记录日志，消息不 ACK 留待回收
            logger.exception("failed handling task failure task=%s", task_id)


async def reclaim_task_pending(r, consumer) -> int:
    """回收长任务队列中空闲超时的 pending 消息并重新处理，返回回收数量。"""
    reclaimed = 0
    start_id = "0-0"
    while True:
        res = await r.xautoclaim(
            TASK_STREAM, TASK_GROUP, consumer,
            min_idle_time=TASK_RECLAIM_IDLE_MS, start_id=start_id, count=10,
        )
        next_id, entries = res[0], res[1]
        for entry_id, fields in entries:
            if fields is None:
                await r.xack(TASK_STREAM, TASK_GROUP, entry_id)
                continue
            logger.info("reclaimed pending task entry=%s task_id=%s", entry_id, fields.get("task_id"))
            await process_task_entry(r, entry_id, fields)
            reclaimed += 1
        if next_id in ("0-0", b"0-0") or not entries:
            break
        start_id = next_id
    return reclaimed


async def task_loop(r):
    """长任务消费者主循环（结构与 inbound_loop 对称）。"""
    consumer = f"worker-tasks-{os.getpid()}"
    try:
        await r.xgroup_create(TASK_STREAM, TASK_GROUP, id="0", mkstream=True)
    except Exception as e:
        if "BUSYGROUP" not in str(e):
            raise
    logger.info("task consumer started consumer=%s stream=%s group=%s", consumer, TASK_STREAM, TASK_GROUP)
    last_reclaim = time.monotonic()
    while True:
        if time.monotonic() - last_reclaim >= RECLAIM_INTERVAL_SECONDS:
            try:
                n = await reclaim_task_pending(r, consumer)
                if n:
                    logger.info("reclaimed %d pending task entries", n)
            except Exception as e:
                logger.exception("task reclaim failed: %s", e)
            last_reclaim = time.monotonic()
        msgs = await r.xreadgroup(TASK_GROUP, consumer, {TASK_STREAM: ">"}, count=1, block=5000)
        for _, entries in msgs or []:
            for msg_id, fields in entries:
                await process_task_entry(r, msg_id, fields)


async def main():
    """Worker 进程入口：创建专用 Redis 连接并并发运行两个消费循环。"""
    # redis-py 8.x 默认 socket_timeout=5s，会打断 block=5000 的 XREADGROUP，必须显式关闭
    r = redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        decode_responses=True,
        socket_timeout=None,
    )
    logger.info("worker starting pid=%s", os.getpid())
    await asyncio.gather(inbound_loop(r), task_loop(r))


if __name__ == "__main__":
    asyncio.run(main())
