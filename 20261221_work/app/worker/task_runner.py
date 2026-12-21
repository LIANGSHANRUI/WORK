"""长任务执行器。

由 Worker 的 process_task_entry 调用 execute_task(task_id)，负责任务的完整执行过程：

任务分两种模式：
1. 演示模式（demo）：指令含“长任务”/“演示”或 context.task_type="demo"，
   按 context.steps（默认 5）个步骤、每步 context.step_seconds（默认 15）秒执行，
   用于演示进度推进与取消；
2. 办公 Agent 模式：固定 3 步（解析指令 -> 调用办公助理处理 -> 整理结果），
   在中间步骤调用办公 Agent 生成回答，并把生效规则注入提示词。

执行期间：
- 每一步更新 steps/progress 并广播进度事件；
- 每一步开始前检查 cancel_requested，用户取消则标记 cancelled 并通知用户；
- 完成后写入 succeeded 结果并通过原 sessionWebhook 或主动消息通知用户；
- 未捕获异常直接抛给队列层（process_task_entry）处理重试 / 死信队列。
"""

import asyncio
import logging
import time
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage

from app.agent.office_agent import get_office_agent
from app.dingtalk import messaging
from app.services import policy_service, task_service

logger = logging.getLogger("task_runner")


def _now_shanghai_str() -> str:
    """返回当前北京时间字符串，格式如 "2026-12-25 15:00 星期五"，注入到 Agent 消息开头。"""
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return f"{now.strftime('%Y-%m-%d %H:%M')} {weekdays[now.weekday()]}"


def _extract_text(content) -> str:
    """从 LangChain 消息 content 中提取纯文本（兼容字符串与内容块列表两种格式）。"""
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


async def _notify(row: dict, text: str) -> None:
    """向任务发起方发送结果通知。

    优先使用任务 context 中的 sessionWebhook 被动回复（需在过期时间前 30 秒内）；
    webhook 不存在、已过期或发送失败时，回退为主动消息：
    - 群聊任务：用 conversation_id 作为 openConversationId 调用群聊接口；
    - 单聊任务：给 user_id 发单聊消息。
    """
    ctx = row.get("context") or {}
    webhook = ctx.get("session_webhook")
    expired_ms = ctx.get("session_webhook_expired_time")
    now_ms = int(time.time() * 1000)
    # 预留 30 秒余量，避免发送时恰好过期
    if webhook and (not expired_ms or int(expired_ms) - 30000 > now_ms):
        try:
            await messaging.reply_webhook(webhook, text)
            return
        except Exception:
            logger.exception("task notify via webhook failed, fallback to active message")
    try:
        is_group = str(ctx.get("is_group", "")).lower() in ("1", "true")
        if is_group and row.get("conversation_id"):
            await messaging.send_active_message(
                "group", text=text, open_conversation_id=row["conversation_id"]
            )
        elif row.get("user_id"):
            await messaging.send_active_message("user", text=text, user_ids=[row["user_id"]])
        else:
            logger.warning("no notify channel for task %s", row.get("id"))
    except Exception:
        logger.exception("task active notify failed task=%s", row.get("id"))


async def _sleep_interruptible(task_id: str, seconds: float) -> bool:
    """逐秒睡眠并检查取消标记，返回 True 表示已取消。

    把长睡眠拆成 1 秒粒度的小段，保证取消请求最多 1 秒内生效。
    """
    remaining = float(seconds)
    while remaining > 0:
        if await task_service.is_cancel_requested(task_id):
            return True
        chunk = min(1.0, remaining)
        await asyncio.sleep(chunk)
        remaining -= chunk
    # 睡眠结束后再检查一次，覆盖边界情况
    return await task_service.is_cancel_requested(task_id)


async def _mark_cancelled(task_id: str, row: dict, steps: list, progress: int) -> None:
    """把任务标记为 cancelled，广播进度并通知用户。"""
    await task_service.finish_task(
        task_id, "cancelled", error="用户取消", progress=progress, steps=steps
    )
    await task_service.publish_progress(task_id, "cancelled", progress, steps, error="用户取消")
    await _notify(row, f"任务 {task_id} 已取消。")


async def execute_task(task_id: str) -> None:
    """执行一个已入队的长任务。异常会抛给队列处理（重试 / DLQ）。"""
    # 原子抢占任务：若返回 None 说明任务非 queued（重复投递或已被处理），直接跳过
    row = await task_service.mark_running(task_id)
    if row is None:
        logger.info("task %s is not queued, skip (duplicate delivery or already handled)", task_id)
        return

    ctx = row.get("context") or {}
    instruction = row.get("instruction") or ""
    user_id = row.get("user_id") or ""

    # 测试钩子：context.simulate_error 用于验证失败重试 / DLQ 流程
    if ctx.get("simulate_error"):
        raise RuntimeError("simulated task failure (test hook)")


    # 判定任务模式与步骤配置
    demo = (
        ctx.get("task_type") == "demo"
        or "长任务" in instruction
        or ("演示" in instruction and ctx.get("task_type") != "agent")
    )
    if demo:
        # 演示模式：步骤数限制在 1~12，步骤名可自定义
        n = max(1, min(12, int(ctx.get("steps") or 5)))
        step_seconds = float(ctx.get("step_seconds") or 15)
        raw_names = list(ctx.get("step_names") or [])
        step_names = [raw_names[i] if i < len(raw_names) else f"执行子任务 {i + 1}" for i in range(n)]
    else:
        # 办公 Agent 模式：固定三步
        n = 3
        step_seconds = 0
        step_names = ["解析指令", "调用办公助理处理", "整理结果"]

    # 初始化步骤列表（全部 pending）并广播初始进度
    steps = [{"name": name, "status": "pending"} for name in step_names]
    await task_service.update_steps(task_id, steps, 0)
    await task_service.publish_progress(task_id, "running", 0, steps)

    answer = ""
    for i in range(n):
        # 当前步骤开始时的进度百分比
        progress_before = int(i / n * 100)
        # 每步开始前检查取消标记
        if await task_service.is_cancel_requested(task_id):
            return await _mark_cancelled(task_id, row, steps, progress_before)

        # 标记当前步骤为进行中并更新/广播
        steps[i]["status"] = "in_progress"
        await task_service.update_steps(task_id, steps, progress_before)
        await task_service.publish_progress(task_id, "running", progress_before, steps)

        if demo:
            # 演示模式：可中断睡眠模拟耗时步骤
            cancelled = await _sleep_interruptible(task_id, step_seconds)
            if cancelled:
                steps[i]["status"] = "cancelled"
                return await _mark_cancelled(task_id, row, steps, progress_before)
        elif i == 1:
            # 办公 Agent 模式：在第二步调用 Agent 生成回答
            agent = get_office_agent()
            content = f"[当前用户 user_id={user_id}，当前时间 {_now_shanghai_str()}（Asia/Shanghai）]\n"
            try:
                active_rules = await policy_service.list_active_rules(user_id)
            except Exception:
                logger.exception("load active rules failed user_id=%s", user_id)
                active_rules = []
            if active_rules:
                content += "[已生效规则（必须遵守）]\n" + "\n".join(f"- {r['rule']}" for r in active_rules) + "\n"
            content += instruction
            res = await agent.ainvoke(
                {"messages": [HumanMessage(content=content)]},
                config={"configurable": {"thread_id": f"task:{task_id}"}, "recursion_limit": 40},
            )
            answer = _extract_text(res["messages"][-1].content)

        # 当前步骤完成，更新步骤状态并广播进度
        steps[i]["status"] = "done"
        progress = int((i + 1) / n * 100)
        await task_service.update_steps(task_id, steps, progress)
        await task_service.publish_progress(task_id, "running", progress, steps)

    # 全部步骤完成：写入成功结果并通知用户
    result = {"answer": answer or f"任务已完成：{instruction}"}
    await task_service.finish_task(task_id, "succeeded", result=result, progress=100, steps=steps)
    await task_service.publish_progress(task_id, "succeeded", 100, steps)
    await _notify(row, f"任务 {task_id} 已完成：{result['answer'][:500]}")
    logger.info("task %s succeeded", task_id)
