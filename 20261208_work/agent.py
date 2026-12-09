"""主从（master-worker）智能体，全部用 create_agent 实现。

主智能体：create_agent(tools=[todo_write, task], state_schema=DuoState)
    - 用 todo_write 维护任务列表（状态保存在图状态里）
    - 用 task 把当前 in_progress 的任务派给从智能体
从智能体：create_agent(tools=[get_weather, calculate])
    - 每次都是全新对话，只能查天气和算术，不能再派发任务
    - 主智能体只拿到它的最终文字，看不到它的工具过程

两个智能体都挂了日志中间件：
    - wrap_tool_call：拦截每次工具调用，打印参数和耗时，工具报错时转成 ToolMessage
    - wrap_model_call：拦截每次模型调用，打印请求概况和模型决定，失败时重试一次
"""

import os
import time
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    ModelRequest,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command
from pydantic import BaseModel, Field

load_dotenv("/teacher_data/wtb/教学文档/大模型教学文档/.env")
load_dotenv()  # 上面的文件不存在时，退回当前目录的 .env

api_key = os.getenv("API_KEY")

ds_model = ChatOpenAI(
    model="deepseek-flash",
    api_key="sk-812c84246a154e4586634cc8e455c3ca",
    base_url="https://api.deepseek.com",
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


# ---------------------------------------------------------------- 从智能体

@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


SUB_SYSTEM = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"


# ---------------------------------------------------------------- 中间件

def _short(value, limit: int = 100) -> str:
    """把日志里的值压成一行短文本，避免刷屏。"""
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def build_logging_middleware(label: str, slug: str) -> list:
    """创建一组日志中间件（主、从智能体各一份）。

    wrap_model_call：每次调用大模型前后打印日志，调用失败时重试一次。
    wrap_tool_call：每次执行工具前后打印日志，工具报错时转成 ToolMessage 交回模型。
    """

    @wrap_model_call(name=f"{slug}_model_log")
    def log_model_call(request, handler):
        tool_names = [
            item["name"] if isinstance(item, dict) else item.name
            for item in request.tools
        ]
        print(
            f"[{label}] 模型请求：{len(request.messages)} 条消息，"
            f"工具：{', '.join(tool_names) or '无'}"
        )
        try:
            response = handler(request)
        except Exception as exc:  # 网络抖动等临时错误，重试一次
            print(f"[{label}] 模型调用失败，重试一次：{exc}")
            response = handler(request)

        message = response.result[0]
        calls = getattr(message, "tool_calls", None) or []
        if calls:
            print(f"[{label}] 模型决定调用：{', '.join(call['name'] for call in calls)}")
        else:
            print(f"[{label}] 模型回答：{_short(message.content)}")
        return response

    @wrap_tool_call(name=f"{slug}_tool_log")
    def log_tool_call(request, handler):
        name = request.tool_call["name"]
        args = request.tool_call.get("args") or {}
        print(f"[{label}] 工具调用：{name}({_short(args, 80)})")
        started = time.perf_counter()
        try:
            result = handler(request)
        except Exception as exc:  # 工具异常不中断整个智能体，交回模型处理
            print(f"[{label}] 工具报错：{name}: {exc}")
            return ToolMessage(
                content=f"Error: {exc}",
                tool_call_id=request.tool_call.get("id", ""),
                name=name,
            )
        print(f"[{label}] 工具完成：{name} 用时 {time.perf_counter() - started:.2f}s")
        return result

    return [log_model_call, log_tool_call]


WORKER_MIDDLEWARE = build_logging_middleware("从", "worker")
MASTER_MIDDLEWARE = build_logging_middleware("主", "master")


worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
    middleware=WORKER_MIDDLEWARE,
)


# ---------------------------------------------------------------- 任务列表

class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed", "未进行", "正在进行", "完成"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return Command(update={"messages": [ToolMessage(content=f"Error: {exc}", tool_call_id=tool_call_id)]})
    return Command(
        update={
            "messages": [ToolMessage(content=render_todos(validated), tool_call_id=tool_call_id)],
            "todos": validated,
            "rounds_since_todo": 0,
        }
    )


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return Command(update={"messages": [ToolMessage(content="Error: prompt is required", tool_call_id=tool_call_id)]})

    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            text = "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。"
        else:
            text = "in_progress 的任务超过一个，无法执行。"
        return Command(update={"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)]})

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    print("[Subagent done]")  # 从智能体的工具调用由它自己的 wrap_tool_call 实时打印

    # 连续 3 次派发任务都没更新过任务列表时，提醒主智能体更新。
    messages = [ToolMessage(content=_final_text(result["messages"]), tool_call_id=tool_call_id)]
    rounds = runtime.state.get("rounds_since_todo", 0) + 1
    if rounds >= 3:
        messages.append(HumanMessage(content="<reminder>Update your todos.</reminder>"))
        rounds = 0
    return Command(update={"messages": messages, "rounds_since_todo": rounds})


# ---------------------------------------------------------------- 主智能体

class DuoState(AgentState):
    """主智能体的状态：在 messages 之外再存任务列表和轮次计数。"""

    todos: list[dict]
    rounds_since_todo: int


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""


@dynamic_prompt
def master_prompt(request: ModelRequest) -> str:
    """每次调用模型前，把当前任务列表拼进系统提示。"""
    todos = request.state.get("todos") or []
    return f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(todos)}"


master_agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    state_schema=DuoState,
    middleware=[master_prompt, *MASTER_MIDDLEWARE],
)


# ---------------------------------------------------------------- 运行演示

def _collect(update) -> dict:
    """stream(updates) 的节点更新可能是 dict，也可能是一串 Command。"""
    items = update if isinstance(update, list) else [update]
    data = {}
    for item in items:
        if isinstance(item, Command):
            data.update(item.update or {})
        elif isinstance(item, dict):
            data.update(item)
    return data


def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    question = "成都今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
            "rounds_since_todo": 0,
        },
        stream_mode="updates",
    ):
        for node, update in event.items():
            data = _collect(update)
            if not data:
                continue
            print(f"\n[{node}]")
            if "todos" in data:
                print(render_todos(data["todos"]))
            if data.get("messages"):
                _show(data["messages"][-1])
