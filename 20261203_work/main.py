# 主从模式（Supervisor）最小示例
# 主 agent 负责决策：把任务派给哪个子 agent；子 agent 干完活回到主 agent；
# 主 agent 判断任务完成后返回 FINISH，结束流程。

from typing import TypedDict, Annotated
from operator import add

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END

llm = ChatOpenAI(
    model="qwen3.8-max",
    api_key="sk-ws-H.XIDDMDR.BYWu.MEUCIDYGH-GwgBN2K37FDXESt9GzG6B77km_Lu-iJnNokL9OAiEA0W9AD75SvZx9go097mm4BgmMVk4we5GOWevhd2KcJFM",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=1,
    extra_body={"enable_thinking": False},
)


# ---------- 状态：所有节点共享 ----------
class State(TypedDict):
    messages: Annotated[list, add]  # 对话历史（累加）
    next: str                       # 主 agent 决定下一步去哪


# ---------- 主 agent：只做决策，不干活 ----------
def supervisor(state: State) -> dict:
    result = llm.invoke([
        SystemMessage(
            "你是主agent。你有两个子agent："
            "worker_a 负责数学计算，worker_b 负责文字创作。"
            "根据对话决定下一步交给哪个子agent；任务都完成了就输出 FINISH。"
            "只输出 worker_a、worker_b 或 FINISH 其中一个词。"
        )
    ] + state["messages"]).content.strip()
    print(f"[主agent] 下一步 -> {result}")
    return {"next": result if result in ("worker_a", "worker_b") else "FINISH"}


# ---------- 子 agent A：数学 ----------
def worker_a(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage("你是数学子agent，只负责算出结果，直接给出答案。")
    ] + state["messages"])
    print(f"[子agent A] {ans.content}")
    return {"messages": [ans]}


# ---------- 子 agent B：写作 ----------
def worker_b(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage("你是创作子agent，只负责写作，直接给出作品。")
    ] + state["messages"])
    print(f"[子agent B] {ans.content}")
    return {"messages": [ans]}


# ---------- 组装图 ----------
graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_node("worker_a", worker_a)
graph.add_node("worker_b", worker_b)

graph.add_edge(START, "supervisor")
# 主 agent 按 next 决定：派给子 agent 或结束（FINISH 映射到 END）
graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {"worker_a": "worker_a", "worker_b": "worker_b", "FINISH": END},
)
# 子 agent 干完都回到主 agent，由主 agent 继续调度
graph.add_edge("worker_a", "supervisor")
graph.add_edge("worker_b", "supervisor")

app = graph.compile()


if __name__ == "__main__":
    # 保存流程图（一行代码，图片写入 flowchart.png）
    app.get_graph().draw_mermaid_png(output_file_path="flowchart.png")
    print("流程图已保存到 flowchart.png")

    result = app.invoke({"messages": [("user", "帮我算 sin5201314°，再写一句关于秋天的诗")]})
    print("\n最终答案：", result["messages"][-1].content)
