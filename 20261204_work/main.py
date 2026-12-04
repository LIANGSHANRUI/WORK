# 主从模式（Supervisor）最小示例：子 agent 直接出结果
# 主 agent 负责分派：能自己回答就直接回答并结束，否则把任务交给子 agent；
# 子 agent 的答案直接作为最终输出，不再返回主 agent 汇总。

from typing import TypedDict, Annotated
from operator import add

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, AIMessage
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


# ---------- 主 agent：分派任务，或者自己直接回答 ----------
def supervisor(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage(
            "你是主agent。子agent：worker_a 负责数学计算，worker_b 负责文字创作。\n"
            "任务需要用到子agent时，只输出 worker_a 或 worker_b 其中一个词；\n"
            "自己就能回答时，直接给出答案。"
        )
    ] + state["messages"]).content.strip()

    if ans in ("worker_a", "worker_b"):
        print(f"[主agent] 指派 -> {ans}")
        return {"next": ans}

    print("[主agent] 直接回答")
    return {"next": "FINISH", "messages": [AIMessage(ans)]}


# ---------- 子 agent A：数学 ----------
def worker_a(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage("你是数学子agent，只负责算出结果，直接给出答案。")
    ] + state["messages"])
    print(f"[子agent A 直接输出] {ans.content}")
    return {"messages": [ans]}


# ---------- 子 agent B：写作 ----------
def worker_b(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage("你是创作子agent，只负责写作，直接给出作品。")
    ] + state["messages"])
    print(f"[子agent B 直接输出] {ans.content}")
    return {"messages": [ans]}


# ---------- 审查-重写：检查最后一条回答，不合格就重写 ----------
def review_rewrite(state: State) -> dict:
    ans = llm.invoke([
        SystemMessage(
            "你是审查员兼重写员。审查最后一条回答是否准确、完整；"
            "合格就原样返回，不合格就重写，只输出最终答案。"
        )
    ] + state["messages"]).content
    print(f"[审查-重写] {ans}")
    return {"messages": [AIMessage(ans)]}


# ---------- 组装图 ----------
graph = StateGraph(State)
graph.add_node("supervisor", supervisor)
graph.add_node("worker_a", worker_a)
graph.add_node("worker_b", worker_b)
graph.add_node("review", review_rewrite)

graph.add_edge(START, "supervisor")
# 主 agent 按 next 决定：派给子 agent，或自己答完后去审查
graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next"],
    {"worker_a": "worker_a", "worker_b": "worker_b", "FINISH": "review"},
)
# 子 agent 的答案先审查（不合格会被重写），再审完就结束
graph.add_edge("worker_a", "review")
graph.add_edge("worker_b", "review")
graph.add_edge("review", END)

app = graph.compile()


def run(question: str) -> None:
    print(f"\n===== 用户：{question} =====")
    result = app.invoke({"messages": [("user", question)]})
    print(f"最终输出：{result['messages'][-1].content}")


if __name__ == "__main__":
    # 保存流程图（一行代码，图片写入 flowchart.png）
    app.get_graph().draw_mermaid_png(output_file_path="flowchart.png")
    print("流程图已保存到 flowchart.png")

    run("帮我算 sin(5201314°) 的值")      # 主 agent 分派给 worker_a
    run("写一句关于秋天的诗")              # 主 agent 分派给 worker_b
    run("用一句话介绍你自己")              # 主 agent 自己直接回答
