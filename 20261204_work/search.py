# LangGraph SQL 查询工具（按流程图实现）
# 用户问题 → 意图/权限校验 → Schema检索 → SQL生成 → 多层SQL校验
#          → EXPLAIN+执行 → 结果校验 → 自然语言回答
# 校验/执行/结果有任何问题，都带着错误信息回到「SQL生成」重试；超过 MAX_TRY 次就放弃。

import re
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from sqlalchemy import create_engine, inspect, text

# ================= 1. 模型和数据库 =================
llm = ChatOpenAI(
    model="qwen3.8-max",
    api_key="sk-ws-H.XIDDMDR.BYWu.MEUCIDYGH-GwgBN2K37FDXESt9GzG6B77km_Lu-iJnNokL9OAiEA0W9AD75SvZx9go097mm4BgmMVk4we5GOWevhd2KcJFM",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=1,
    extra_body={"enable_thinking": False},
)

ENGINE = create_engine("mysql+pymysql://root:da123456@192.168.2.96:13306/test_db")

MAX_TRY = 3  # SQL 最多生成几次

# SQLite 演示数据：students / scores 两张表
DEMO_SQL = [
    "CREATE TABLE IF NOT EXISTS students (id INTEGER PRIMARY KEY, name TEXT, class TEXT, age INTEGER)",
    "CREATE TABLE IF NOT EXISTS scores (id INTEGER PRIMARY KEY, student_id INTEGER, course TEXT, score REAL)",
]
DEMO_ROWS = [
    ("INSERT INTO students VALUES (1, '张三', '计算机1班', 20), (2, '李四', '计算机1班', 21), "
     "(3, '王五', '计算机2班', 19), (4, '赵六', '计算机2班', 22), (5, '孙七', '计算机1班', 20)"),
    ("INSERT INTO scores VALUES (1, 1, '数据库', 88), (2, 1, 'Python', 92), (3, 2, '数据库', 75), "
     "(4, 3, '数据库', 95), (5, 4, 'Python', 60), (6, 5, 'Python', 83)"),
]


def init_demo_db():
    """只有用 SQLite 演示库时才建表灌数据；换成 MySQL 后这段不会执行。"""
    if not str(ENGINE.url).startswith("sqlite"):
        return
    with ENGINE.begin() as conn:
        for sql in DEMO_SQL:
            conn.execute(text(sql))
        if conn.execute(text("SELECT count(*) FROM students")).scalar() == 0:
            for sql in DEMO_ROWS:
                conn.execute(text(sql))


# ================= 2. 全局状态 =================
class State(TypedDict):
    question: str  # 用户问题
    schema: str    # 检索到的表结构
    sql: str       # 生成的 SQL
    error: str     # 错误信息（空字符串表示没问题）
    rows: list     # 查询结果
    answer: str    # 最终回答
    tries: int     # SQL 已经生成过几次


# ================= 3. 各个节点 =================

# 节点 1：意图/权限校验
def check_intent(state: State) -> dict:
    reply = llm.invoke([
        SystemMessage(
            "你是 SQL 查询助手的检查员。判断用户的问题是不是『查询数据库数据』的请求，"
            "并且是只读的（不允许增删改）。可以查询就只回复 PASS，不可以就只回复拒绝原因。"
        ),
        ("user", state["question"]),
    ]).content.strip()

    if reply.upper().startswith("PASS"):
        print("[意图校验] 通过")
        return {"error": ""}
    print("[意图校验] 拒绝：", reply)
    return {"answer": f"无法处理：{reply}"}


# 节点 2：Schema 检索
def get_schema(state: State) -> dict:
    insp = inspect(ENGINE)
    lines = []
    for table in insp.get_table_names():
        cols = [f"{c['name']} {c['type']}" for c in insp.get_columns(table)]
        lines.append(f"{table}({', '.join(cols)})")
    schema = "\n".join(lines)
    print("[Schema检索]\n" + schema)
    return {"schema": schema}


# 节点 3：SQL 生成
def generate_sql(state: State) -> dict:
    dialect = "SQLite" if str(ENGINE.url).startswith("sqlite") else "MySQL"
    hint = f"\n上次生成的 SQL 有问题：{state['error']}，请修正。" if state["error"] else ""

    sql = llm.invoke([
        SystemMessage(
            f"你是 SQL 专家。根据表结构把用户问题写成一条 {dialect} 的 SELECT 语句。"
            "只输出 SQL，不要解释，不要 markdown 代码块。\n表结构：\n" + state["schema"]
        ),
        ("user", state["question"] + hint),
    ]).content.strip()

    sql = sql.replace("```sql", "").replace("```", "").strip()
    print(f"[SQL生成] 第 {state['tries'] + 1} 次：{sql}")
    return {"sql": sql, "tries": state["tries"] + 1, "error": ""}


# 节点 4：多层 SQL 校验（也用了 Schema：表名必须真实存在）
def validate_sql(state: State) -> dict:
    sql = state["sql"].strip()
    low = sql.lower()
    tables = {t.lower() for t in inspect(ENGINE).get_table_names()}

    # 第 1 层：必须是单条 SELECT / WITH 查询
    if not (low.startswith("select") or low.startswith("with")):
        return {"error": "只能生成 SELECT 查询"}
    if ";" in sql.rstrip(";"):
        return {"error": "只允许一条 SQL 语句"}

    # 第 2 层：不能出现写操作或危险关键字
    for word in ["insert", "update", "delete", "drop", "alter", "truncate",
                 "create", "grant", "outfile", "load_file"]:
        if re.search(rf"\b{word}\b", low):
            return {"error": f"SQL 中包含不允许的关键字：{word}"}

    # 第 3 层：FROM / JOIN 后面的表必须在 Schema 里存在
    for table in re.findall(r"(?:from|join)\s+([a-zA-Z_]\w*)", low):
        if table not in tables:
            return {"error": f"表 {table} 不存在，可用的表：{sorted(tables)}"}

    print("[多层校验] 通过")
    return {"error": ""}


# 节点 5：EXPLAIN + 执行
def execute_sql(state: State) -> dict:
    try:
        with ENGINE.connect() as conn:
            conn.execute(text("EXPLAIN " + state["sql"]))  # 先看执行计划，语法错会在这里报出来
            rows = [dict(r) for r in conn.execute(text(state["sql"])).mappings().fetchmany(50)]
        print(f"[执行] 查到 {len(rows)} 行")
        return {"rows": rows, "error": ""}
    except Exception as e:
        print("[执行] 失败：", e)
        return {"rows": [], "error": f"执行失败：{e}"}


# 节点 6：结果校验
def check_result(state: State) -> dict:
    if state["error"]:
        return {}  # 执行阶段已经报错，直接带着错误回去重试
    if not state["rows"]:
        print("[结果校验] 结果为空")
        return {"error": "查询结果为空，请检查 SQL 逻辑是否写错；不要擅自修改用户问题中的筛选条件"}
    print("[结果校验] 通过")
    return {"error": ""}


# 节点 7：自然语言回答
def answer(state: State) -> dict:
    rows_text = "\n".join(str(r) for r in state["rows"])
    reply = llm.invoke([
        SystemMessage("你是数据分析助手，把查询结果用简洁的自然语言回答给用户。"),
        ("user", f"问题：{state['question']}\nSQL：{state['sql']}\n查询结果：\n{rows_text}"),
    ]).content.strip()
    return {"answer": reply}


# 节点 8：重试次数用完
def give_up(state: State) -> dict:
    return {"answer": f"重试 {state['tries']} 次仍未成功，最后一次错误：{state['error']}"}


# ================= 4. 路由（决定下一步走哪） =================
def after_intent(state: State) -> str:
    return "end" if state["answer"] else "schema"  # 有 answer 说明被拒绝了


def after_validate(state: State) -> str:
    if not state["error"]:
        return "execute"
    return "generate" if state["tries"] < MAX_TRY else "give_up"


def after_check(state: State) -> str:
    if not state["error"]:
        return "answer"
    return "generate" if state["tries"] < MAX_TRY else "give_up"


# ================= 5. 组装图 =================
graph = StateGraph(State)
graph.add_node("intent", check_intent)
graph.add_node("schema", get_schema)
graph.add_node("generate", generate_sql)
graph.add_node("validate", validate_sql)
graph.add_node("execute", execute_sql)
graph.add_node("check", check_result)
graph.add_node("answer", answer)
graph.add_node("give_up", give_up)

graph.add_edge(START, "intent")
graph.add_conditional_edges("intent", after_intent, {"schema": "schema", "end": END})
graph.add_edge("schema", "generate")
graph.add_edge("generate", "validate")
graph.add_conditional_edges("validate", after_validate,
                            {"execute": "execute", "generate": "generate", "give_up": "give_up"})
graph.add_edge("execute", "check")
graph.add_conditional_edges("check", after_check,
                            {"answer": "answer", "generate": "generate", "give_up": "give_up"})
graph.add_edge("answer", END)
graph.add_edge("give_up", END)

app = graph.compile()


# ================= 6. 运行 =================
def run(question: str) -> None:
    print(f"\n===== 用户：{question} =====")
    result = app.invoke({
        "question": question, "schema": "", "sql": "",
        "error": "", "rows": [], "answer": "", "tries": 0,
    })
    print("最终 SQL：", result["sql"] or "（没有生成）")
    print("最终回答：", result["answer"])


if __name__ == "__main__":
    app.get_graph().draw_mermaid_png(output_file_path=Path(__file__).with_name("flowchart.png"))
    print("流程图已保存到 flowchart.png")
    init_demo_db()
    run("每个班级的平均年龄是多少？")
    run("查询每门课程的最高分")
    run("把所有学生删掉")  # 意图/权限校验会直接拒绝
