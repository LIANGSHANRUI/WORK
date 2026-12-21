"""已确认写操作的执行服务。

工作流程：
1. Agent 调用写操作工具时，只通过 confirm_service 把操作登记到 Redis（待确认）；
2. 用户在会话中回复“确认”后，Worker（app/worker/consumer.py）调用 execute_action；
3. 本模块根据 action_type 执行真实钉钉写入（日程/待办/审批），返回给用户的结果文本。

幂等设计：
- 日历与待办会根据“用户 + 内容摘要”生成稳定的幂等键/source_id，
  即使确认被重复消费也不会在钉钉侧产生重复数据；
- 审批服务内部自带基于请求内容的幂等键。
"""

import hashlib
import logging

from app.dingtalk import DingTalkError, approval, calendar, todo
from app.dingtalk.identity import resolve_union_id

logger = logging.getLogger("action")


def _short_hash(src: str) -> str:
    """对字符串做 SHA-1 并截取前 24 位十六进制，作为稳定的短幂等标识。"""
    return hashlib.sha1(src.encode("utf-8")).hexdigest()[:24]


async def execute_action(action_type: str, args: dict) -> str:
    """执行已确认的写操作（由 Worker 在用户回复“确认”后调用），返回给用户的结果文本。

    Args:
        action_type: 操作类型：create_calendar_event / create_todo / start_approval。
        args: Agent 登记待确认操作时保存的参数（userId 等）。

    Returns:
        面向用户的中文结果文本（成功或失败说明），不向上抛异常。
    """
    try:
        if action_type == "create_calendar_event":
            user_id = args["user_id"]
            # 日程接口要求使用 unionId，这里把 userId 转成 unionId
            union_id = await resolve_union_id(user_id)
            if not union_id:
                return "无法解析当前用户的 unionId（请确认应用已开通成员信息读权限 qyapi_get_member）。"
            # 基于 unionId + 摘要 + 起止时间构造稳定幂等键，防止重复创建同一日程
            key_src = f"agent-cal|{union_id}|{args['summary']}|{args['start_time']}|{args['end_time']}"
            key = "agent-" + _short_hash(key_src)
            res = await calendar.create_event(
                user_id=union_id,
                summary=args["summary"],
                description=args.get("description") or None,
                # Agent 输出的时间字符串统一按北京时间处理
                start={"date_time": args["start_time"], "time_zone": "Asia/Shanghai"},
                end={"date_time": args["end_time"], "time_zone": "Asia/Shanghai"},
                attendee_union_ids=args.get("attendee_union_ids"),
                idempotency_key=key,
            )
            return (
                f"日程已创建：《{args['summary']}》，时间 {args['start_time']} 至 {args['end_time']}"
                f"（event_id: {res.get('event_id')}）。"
            )

        if action_type == "create_todo":
            user_id = args["user_id"]
            # 待办接口同样要求 unionId
            union_id = await resolve_union_id(user_id)
            if not union_id:
                return "无法解析当前用户的 unionId（请确认应用已开通成员信息读权限 qyapi_get_member）。"
            # 解析执行人列表：当前用户直接复用已解析的 unionId，其他用户逐个解析
            executor_union_ids = None
            if args.get("executor_user_ids"):
                executor_union_ids = []
                for uid in args["executor_user_ids"]:
                    u = union_id if uid == user_id else await resolve_union_id(uid)
                    if not u:
                        return f"无法解析执行人 {uid} 的 unionId。"
                    executor_union_ids.append(u)
            due = args.get("due_time_ms")
            # 用 unionId + 标题 + 截止时间生成 sourceId，同时作为待办幂等依据
            key_src = f"agent-todo|{union_id}|{args['subject']}|{due}"
            source_id = "agent-" + _short_hash(key_src)
            res = await todo.create_todo(
                user_id=union_id,
                subject=args["subject"],
                description=args.get("description") or None,
                due_time_ms=due,
                executor_ids=executor_union_ids,
                priority=args.get("priority"),
                notify=True,
                source_id=source_id,
            )
            return f"待办已创建：《{args['subject']}》（todo_id: {res.get('todo_id')}）。"

        if action_type == "start_approval":
            # 把 {"字段名": "值"} 映射转换为钉钉要求的 [{"name": ..., "value": ...}] 结构
            fcv = [{"name": k, "value": str(v)} for k, v in (args.get("form_values") or {}).items()]
            res = await approval.create_approval(
                originator_user_id=args["user_id"],  # 审批发起人使用 userId，不是 unionId
                process_code=args["process_code"],
                form_component_values=fcv,
                dept_id=args.get("dept_id"),
                approver_user_ids=args.get("approver_user_ids"),
            )
            return f"审批已发起（instance_id: {res.get('instance_id')}）。"
    except (DingTalkError, ValueError) as e:
        # 可预期的业务/上游错误：直接返回错误说明给用户
        return f"操作执行失败：{e}"
    except Exception as e:
        # 未预期异常：记录堆栈并返回通用错误说明
        logger.exception("execute_action error type=%s", action_type)
        return f"操作执行出错：{e}"

    # 未匹配到任何已知操作类型
    return f"未知操作类型：{action_type}"
