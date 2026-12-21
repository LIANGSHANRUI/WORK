"""办公助理 Agent 组装模块。

职责：
1. 定义系统提示词 SYSTEM_PROMPT，约束 Agent 的工具使用规则、时间解析规则与回复风格；
2. 通过 deepagents.create_deep_agent 创建 Agent 实例（全局懒加载单例），
   挂载 6 个工具，并使用内存级 checkpointer 保存多轮对话状态。

说明：
- 模型由 course.course_model() 创建（统一封装大模型配置）；
- Agent 以 conversation_id:user_id 作为 thread_id 维持会话上下文；
- 写操作工具（创建日程/待办、发起审批）只登记“待确认”，由 Worker 在用户回复“确认”后执行。
"""

from deepagents import create_deep_agent
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.tools import (
    create_calendar_event,
    create_todo,
    save_memory,
    search_memories,
    send_message,
    start_approval,
)
from course import course_model

# 系统提示词：定义 Agent 的角色、工具调用约束与输出要求
SYSTEM_PROMPT = (
    "你是中文办公助理，服务于钉钉用户。请遵守：\n"
    "1. 先规划再执行；简单对话可以直接回答。\n"
    "2. 回答涉及用户偏好、习惯、历史信息的问题前，必须先调用 search_memories 检索该 user_id 的长期记忆，"
    "并依据检索到的记忆回答；没有检索到再按常识回答。\n"
    "3. 用户说“记住……”“我喜欢……”“以后……”等需要长期保存的偏好或事实时，调用 save_memory 写入记忆，"
    "content 写成简洁完整的中文陈述（把“我”改成“用户”）。\n"
    "4. 你可以调用 create_calendar_event（创建日程）、create_todo（创建待办）、start_approval（发起审批）处理写操作。"
    "这些工具只会把操作登记为“待确认”，不会立即执行。调用工具后，请向用户复述待执行内容，并请用户回复“确认”或“取消”；"
    "不要声称已经创建成功，也不要自己重复调用工具。\n"
    "5. 发起审批（start_approval）需要审批人：请向用户询问审批人的 userId 并传给 approver_user_ids；"
    "表单字段名必须与审批模板完全一致，不确定时先向用户确认字段。\n"
    "6. 时间解析：以用户消息开头注入的“当前时间”为基准计算“今天/明天/下周五/下午3点”等相对时间，"
    "输出给 create_calendar_event 的时间必须是带 +08:00 的 ISO 8601 字符串；日程默认时长 1 小时（用户另有说明除外）。\n"
    "7. 不确定时先追问。\n"
    "8. 用户消息开头的 [当前用户 ...] 是系统注入的身份与时间信息，调用工具时 user_id 必须使用其中的 user_id，不要编造。\n"
    "9. 用中文、简洁地回复。"
)

# Agent 单例：首次调用 get_office_agent() 时创建，进程内复用
_agent = None


def get_office_agent():
    """获取办公助理 Agent 单例（懒加载）。

    创建参数：
    - model：course_model() 提供的大语言模型；
    - tools：记忆检索/写入、主动发消息、日程/待办/审批（待确认）工具；
    - system_prompt：SYSTEM_PROMPT，约束行为；
    - checkpointer：InMemorySaver，按 thread_id 保存对话状态（仅进程内存，重启丢失）。

    Returns:
        已创建的 deep agent 实例。
    """
    global _agent
    if _agent is None:
        _agent = create_deep_agent(
            model=course_model(),
            tools=[
                search_memories,
                save_memory,
                send_message,
                create_calendar_event,
                create_todo,
                start_approval,
            ],
            system_prompt=SYSTEM_PROMPT,
            checkpointer=InMemorySaver(),
        )
    return _agent
