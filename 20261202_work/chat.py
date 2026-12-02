from typing import TypedDict, Annotated
import operator

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver


# ---------- 模型与工具（沿用 test1.py）----------
model = ChatOpenAI(model="qwen3.8-max",api_key="sk-ws-H.XHYMRPY.OHHZ.MEUCIQDCpeuxuUWWKMhA2bg-thGX9815xP7Yvx_5svEGW4TKoQIgDZAEOctMuNHT7rLLJb6SSTDEiJZDphcwsl5ojUxdoKM",base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
                    temperature=1.2,
                    top_p=0.9,
                    extra_body={"enable_thinking": False})


def get_weather(city: str) -> str:  # 返回天气信息
    return f"The weather in {city} is sunny."


def add(a: int, b: int) -> int:  # 返回两个数的和
    return a + b


TOOL_FUNCS = {"get_weather": get_weather, "add": add}

tools = """
get_weather(city: str) -> str: # city: 城市名称，返回天气信息
add(a: int, b: int) -> int: # a: 第一个数  b: 第二个数，返回两个数的和

例子: {"tool_name": "get_weather", "parameters": {"city": "北京"}}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", '''你是一个ai助手，你有以下工具可以使用：{tool}，请根据用户的问题选择合适的工具。
你必须只输出一个 JSON 对象。
需要调用工具时：
{{"tool_name": "get_weather", "parameters": {{"city": "北京"}}}}
不需要工具时：
{{"content_message": "回复用户的内容"}}'''),
    MessagesPlaceholder(variable_name="history"),
])

chain = prompt | model | JsonOutputParser()


# ---------- 状态 ----------
class State(TypedDict):
    messages: Annotated[list, operator.add]  # 对话历史
    action: dict  # 本轮模型的输出（调用工具 或 回复用户）


# ---------- 节点 1：chatbot ----------
def chatbot(state: State) -> dict:
    if state["messages"][-1].content == "exit":  # 用户想退出
        print("再见！")
        return {"action": {}}

    action = chain.invoke({"tool": tools, "history": state["messages"]})

    if "tool_name" in action:  # 需要调用工具，先不写入历史
        return {"action": action}

    print("助手:", action["content_message"])  # 直接回复用户
    return {"action": action, "messages": [AIMessage(action["content_message"])]}


# ---------- 节点 2：human（等待用户输入）----------
def human(state: State) -> dict:
    user_input = input("你: ")
    return {"messages": [HumanMessage(content=user_input)]}


# ---------- 节点 3：tools（执行工具）----------
def tools_node(state: State) -> dict:
    action = state["action"]
    result = TOOL_FUNCS[action["tool_name"]](**action["parameters"])
    print("工具结果:", result)
    return {"messages": [HumanMessage(content=f"工具执行结果：{result}")]}


# ---------- 条件边：chatbot 之后去哪 ----------
def route(state: State) -> str:
    action = state["action"]
    if "tool_name" in action:  # 调用工具
        return "tools"
    if "content_message" in action:  # 已回复，等用户下一句
        return "human"
    return END  # 用户输入 exit


# ---------- 组装图（对照图片）----------
graph = StateGraph(State)

graph.add_node("chatbot", chatbot)
graph.add_node("human", human)
graph.add_node("tools", tools_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", route, ["human", "tools", END])
graph.add_edge("human", "chatbot")
graph.add_edge("tools", "chatbot")

app = graph.compile(checkpointer=InMemorySaver())  # 用 checkpointer 保存对话记忆


if __name__ == "__main__":
    # ---------- 构建图并导出 ----------
    print(app.get_graph().draw_mermaid())  # 打印 Mermaid 文本流程图
    try:
        app.get_graph().draw_mermaid_png(output_file_path="graph.png")  # 导出 PNG（需联网）
        print("流程图已保存为 graph.png")
    except Exception as e:
        print("PNG 导出失败：", e)

    config = {"configurable": {"thread_id": "1"}, "recursion_limit": 1000}
    first = input("你: ")
    app.invoke({"messages": [HumanMessage(content=first)], "action": {}}, config)
