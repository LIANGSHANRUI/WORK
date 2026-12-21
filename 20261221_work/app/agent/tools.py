"""办公助理 Agent 可调用的工具集合。

包含 6 个 LangChain @tool：
1. search_memories：检索用户长期记忆；
2. save_memory：写入/更新用户长期记忆；
3. send_message：主动发送钉钉消息；
4. create_calendar_event：登记“创建日程”待确认操作；
5. create_todo：登记“创建待办”待确认操作；
6. start_approval：登记“发起审批”待确认操作。

设计约定：
- 工具的 docstring 会被 LangChain 作为工具描述暴露给大模型，因此需保持清晰准确；
- 写操作工具不直接调用钉钉，而是通过 confirm_service.propose_action 写入 Redis 待确认队列，
  等待用户回复“确认/取消”后由 Worker 的 action_service 真正执行；
- 工具内部捕获异常并返回中文错误文本，避免异常中断 Agent 对话。
"""

import json

from langchain_core.tools import tool

from app.dingtalk import DingTalkError, messaging
from app.services import confirm_service, memory_service


@tool
async def search_memories(user_id: str, query: str, top_k: int = 5) -> str:
    """检索用户长期记忆。

    Args:
        user_id: 当前用户的 ID（使用系统注入的当前用户 user_id）。
        query: 检索关键词或问题，如“会议偏好”“开会时间”。
        top_k: 返回条数，默认 5。
    """
    # 调用记忆服务做关键词 + 向量混合检索；异常时降级为错误文本返回给模型
    try:
        items = await memory_service.search_memories(user_id=user_id, query=query, top_k=top_k)
    except Exception as e:
        return f"检索记忆失败：{e}"
    # 没有匹配记忆时给出明确提示，避免模型凭空编造用户偏好
    if not items:
        return "未检索到相关记忆。"
    # 只返回模型需要的精简字段，减少 token 消耗
    brief = [
        {"content": i["content"], "kind": i["kind"], "score": i["score"], "created_at": i["created_at"]}
        for i in items
    ]
    return json.dumps(brief, ensure_ascii=False)


@tool
async def save_memory(user_id: str, content: str, kind: str = "preference", importance: float = 0.7) -> str:
    """写入或更新用户长期记忆。

    当用户说“记住……”“我喜欢……”“以后默认……”等需要长期保存的偏好或事实时调用。

    Args:
        user_id: 当前用户的 ID（使用系统注入的当前用户 user_id）。
        content: 要记住的内容，用简洁完整的中文陈述，如“用户喜欢把会议安排在上午9点”。
        kind: 记忆类型，preference（偏好）| fact（事实）| task_summary | feedback | experience。
        importance: 重要度 0~1，默认 0.7。
    """
    # source 固定标记为 agent，便于区分记忆来源（agent / 反馈 / 接口）
    try:
        res = await memory_service.add_memory(
            user_id=user_id, content=content, kind=kind, source="agent", importance=importance
        )
    except Exception as e:
        return f"保存记忆失败：{e}"
    return json.dumps(res, ensure_ascii=False)


@tool
async def send_message(target_type: str, user_ids: list[str], text: str) -> str:
    """主动发送钉钉消息。

    Args:
        target_type: user（单聊）| group（群聊）。
        user_ids: 接收人 userId 列表（target_type=user 时必填）。
        text: 消息文本。
    """
    # 主动消息需要应用级 accessToken，内部通过 dingtalk_request 自动处理
    try:
        res = await messaging.send_active_message(target_type=target_type, user_ids=user_ids, text=text)
        # 只回传发送状态与钉钉消息追踪 key，避免把完整响应体塞给模型
        return json.dumps({"sent": res.get("sent"), "processQueryKey": res.get("processQueryKey")}, ensure_ascii=False)
    except (DingTalkError, ValueError) as e:
        return f"发送消息失败：{e}"


@tool
async def create_calendar_event(
    user_id: str,
    summary: str,
    start_time: str,
    end_time: str,
    description: str = "",
    attendee_union_ids: list[str] | None = None,
) -> str:
    """准备创建钉钉日程（不会立即执行）。

    调用后系统会把操作登记为“待确认”，用户回复“确认”后才会真正写入钉钉日历；
    因此调用本工具后，请告诉用户已准备好创建的内容并请其回复 确认 或 取消。

    Args:
        user_id: 当前用户 ID（使用系统注入的 user_id）。
        summary: 日程标题，如“评审会”。
        start_time: 开始时间，ISO 8601 带时区，如 "2026-12-25T15:00:00+08:00"。
        end_time: 结束时间，ISO 8601 带时区，如 "2026-12-25T16:00:00+08:00"。
        description: 日程描述，可空。
        attendee_union_ids: 参会人 unionId 列表，可空（默认只有自己）。
    """
    # 汇总待执行参数，统一存入待确认操作 args 中
    args = {
        "user_id": user_id,
        "summary": summary,
        "start_time": start_time,
        "end_time": end_time,
        "description": description,
        "attendee_union_ids": attendee_union_ids,
    }
    # 登记到 Redis 待确认队列（依赖当前会话上下文），等待用户文字确认
    try:
        action = await confirm_service.propose_action("create_calendar_event", args)
    except Exception as e:
        return f"登记待确认操作失败：{e}"
    # 返回给模型的操作回执，使其能向用户复述并引导回复“确认/取消”
    return (
        f"已登记待确认操作（action_id={action['action_id']}）：创建日程《{summary}》，"
        f"{start_time} 至 {end_time}。尚未执行，等待用户回复确认。"
    )


@tool
async def create_todo(
    user_id: str,
    subject: str,
    description: str = "",
    due_time_ms: int | None = None,
    executor_user_ids: list[str] | None = None,
    priority: int | None = None,
) -> str:
    """准备创建钉钉待办（不会立即执行）。

    调用后系统会把操作登记为“待确认”，用户回复“确认”后才会真正写入钉钉待办。

    Args:
        user_id: 当前用户 ID（使用系统注入的 user_id）。
        subject: 待办标题。
        description: 待办描述，可空。
        due_time_ms: 截止时间 Unix 毫秒时间戳，可空。
        executor_user_ids: 执行人 userId(staffId) 列表，可空（默认当前用户）。
        priority: 优先级 10/20/30/40，可空。
    """
    # 汇总待执行参数（执行人仍为 userId，真正执行时再转换为 unionId）
    args = {
        "user_id": user_id,
        "subject": subject,
        "description": description,
        "due_time_ms": due_time_ms,
        "executor_user_ids": executor_user_ids,
        "priority": priority,
    }
    # 登记待确认操作，不直接调用钉钉
    try:
        action = await confirm_service.propose_action("create_todo", args)
    except Exception as e:
        return f"登记待确认操作失败：{e}"
    return (
        f"已登记待确认操作（action_id={action['action_id']}）：创建待办《{subject}》。"
        "尚未执行，等待用户回复确认。"
    )


@tool
async def start_approval(
    user_id: str,
    process_code: str,
    form_values: dict[str, str],
    dept_id: int | None = None,
    approver_user_ids: list[str] | None = None,
) -> str:
    """准备在钉钉发起审批实例（不会立即执行）。

    调用后系统会把操作登记为“待确认”，用户回复“确认”后才会真正发起审批。

    Args:
        user_id: 当前用户 ID（使用系统注入的 user_id，即发起人 userId）。
        process_code: 审批模板 processCode。
        form_values: 审批表单字段名到值的映射，字段名必须与审批模板完全一致，如 {"请假事由": "个人事务"}。
        dept_id: 发起人部门 ID，可空（会自动从用户详情解析）。
        approver_user_ids: 审批人 userId 列表（多数模板必填）。
    """
    # 汇总待执行参数；form_values 在执行时会转换为钉钉要求的 formComponentValues 列表
    args = {
        "user_id": user_id,
        "process_code": process_code,
        "form_values": form_values,
        "dept_id": dept_id,
        "approver_user_ids": approver_user_ids,
    }
    # 登记待确认操作，由用户确认后再真正发起审批
    try:
        action = await confirm_service.propose_action("start_approval", args)
    except Exception as e:
        return f"登记待确认操作失败：{e}"
    return (
        f"已登记待确认操作（action_id={action['action_id']}）：发起审批（模板 {process_code}）。"
        "尚未执行，等待用户回复确认。"
    )
