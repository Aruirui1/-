from typing import Annotated, TypedDict
from operator import add

import re
import sqlite3

from langgraph.graph import StateGraph, START, END



DB = sqlite3.connect(":memory:", check_same_thread=False)
DB.row_factory = sqlite3.Row

DB.executescript("""
CREATE TABLE departments (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE employees (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    dept_id INTEGER,
    salary  REAL
);

INSERT INTO departments VALUES
    (1, '研发部'),
    (2, '销售部'),
    (3, '财务部');

INSERT INTO employees VALUES
    (1, '张三', 1, 18000),
    (2, '李四', 1, 22000),
    (3, '王五', 2, 15000),
    (4, '赵六', 2, 12000),
    (5, '钱七', 3, 16000);
""")

# Schema 检索节点返回给模型/生成器的表结构
SCHEMA = """departments(id, name)
employees(id, name, dept_id, salary)"""

ALLOWED_ROLES = {"analyst", "admin"}
FORBIDDEN_SQL = r"\b(insert|update|delete|drop|alter|truncate|create|attach|pragma)\b"
MAX_RETRY = 2


class State(TypedDict):
    question: str
    role: str
    intent: str
    allowed: bool
    schema: str
    sql: str
    check_log: Annotated[list[str], add]   # 每次多层校验的记录，追加保存
    plan: str
    columns: list[str]
    rows: list[tuple]
    error: str
    note: str
    retry: int
    answer: str


#  节点 

def user_question(state: State) -> State:
    print(f"\n[用户问题] {state['question']}（角色：{state['role']}）")
    return {}


def intent_check(state: State) -> State:
    q = state["question"]
    allowed = state["role"] in ALLOWED_ROLES

    if any(word in q for word in ("你好", "谢谢", "再见")):
        intent = "闲聊"
    elif any(word in q for word in ("删除", "修改", "更新", "插入")):
        intent = "数据修改"
        allowed = False
    else:
        intent = "数据查询"

    print(f"[意图/权限校验] 意图：{intent}，"
          f"权限：{'通过' if allowed else '拒绝'}")
    return {"intent": intent, "allowed": allowed}


def route_intent(state: State) -> str:
    # 闲聊、写操作、无权限都不进 SQL 流程，直接交给自然语言回答
    if state["intent"] != "数据查询" or not state["allowed"]:
        return "自然语言回答"
    return "Schema 检索"


def schema_search(state: State) -> State:
    tables = ["departments", "employees"]
    print(f"[Schema 检索] 命中 {len(tables)} 张表：{', '.join(tables)}")
    return {"schema": SCHEMA}


def sql_generate(state: State) -> State:
    q = state["question"]
    error = state["error"]

    # 有错误就按错误类型改写；重试到上限后固定用一条安全查询兜底
    if state["retry"] >= MAX_RETRY:
        sql = "SELECT id, name, dept_id, salary FROM employees LIMIT 5"
    elif "结果为空" in error:
        sql = "SELECT id, name, dept_id, salary FROM employees LIMIT 5"
    elif any(key in error for key in ("不存在", "非法", "语法", "执行失败")):
        sql = "SELECT id, name, dept_id, salary FROM employees LIMIT 5"
    elif "LIMIT" in error:
        sql = state["sql"].rstrip(" ;") + " LIMIT 10"
    elif ("平均" in q or "均值" in q) and ("工资" in q or "薪资" in q):
        sql = ("SELECT dept_id, AVG(salary) AS avg_salary "
               "FROM employees GROUP BY dept_id LIMIT 10")
    elif ("最高" in q or "最多" in q) and ("工资" in q or "薪资" in q):
        sql = "SELECT name, salary FROM employees ORDER BY salary DESC LIMIT 1"
    elif "人数" in q or "多少人" in q or "多少个" in q:
        sql = "SELECT COUNT(*) AS total FROM employees LIMIT 1"
    elif "部门" in q and ("哪些" in q or "列表" in q):
        sql = "SELECT id, name FROM departments LIMIT 10"
    elif "工资" in q and ("大于" in q or "超过" in q):
        number = re.search(r"(\d+)", q)
        value = number.group(1) if number else "20000"
        sql = (f"SELECT id, name, dept_id, salary FROM employees "
               f"WHERE salary > {value} LIMIT 10")
    elif "订单" in q or "orders" in q.lower():
        # 故意生成一个不存在的表，用来触发多层校验里的表名校验
        sql = "SELECT * FROM orders LIMIT 10"
    else:
        sql = "SELECT id, name, dept_id, salary FROM employees LIMIT 5"

    print(f"[SQL 生成] {sql}")
    return {"sql": sql, "error": ""}


def sql_validate(state: State) -> State:
    sql = state["sql"].strip()
    low = sql.lower()
    logs = []
    error = ""

    # 第 1 层：只允许 SELECT，且不能包含写操作关键字
    if not low.startswith("select"):
        error = "非法 SQL：只允许 SELECT"
    elif re.search(FORBIDDEN_SQL, low):
        error = "非法 SQL：包含写操作关键字"
    elif ";" in sql.rstrip("; ").strip():
        error = "非法 SQL：不允许多条语句"

    # 第 2 层：语法和字段能否通过 SQLite 预编译（EXPLAIN）
    if not error:
        try:
            DB.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        except sqlite3.Error as e:
            error = f"SQL 语法/字段错误：{e}"

    # 第 3 层：引用的表必须真实存在
    if not error:
        tables = re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", low)
        exists = {row["name"] for row in DB.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        missing = [t for t in tables if t not in exists]
        if missing:
            error = f"表不存在：{', '.join(missing)}"

    # 第 4 层：必须带 LIMIT，防止全表扫描
    if not error and "limit" not in low:
        error = "缺少 LIMIT，禁止全表扫描"

    logs.append(f"{'通过' if not error else '失败'}：{sql}")
    print(f"[多层 SQL 校验] {logs[-1]}")
    return {"check_log": logs, "error": error}


def route_sql_check(state: State) -> str:
    if state["error"]:
        return "失败_SQL校验"
    return "EXPLAIN + 执行"


def explain_execute(state: State) -> State:
    sql = state["sql"]

    try:
        plan_rows = DB.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        plan = "；".join(row["detail"] for row in plan_rows)

        cursor = DB.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = [tuple(row) for row in cursor.fetchall()]

        print(f"[EXPLAIN + 执行] 执行计划：{plan}")
        print(f"[EXPLAIN + 执行] 返回 {len(rows)} 行")
        return {"plan": plan, "columns": columns, "rows": rows, "error": ""}
    except sqlite3.Error as e:
        print(f"[EXPLAIN + 执行] 执行失败：{e}")
        return {"plan": "", "columns": [], "rows": [], "error": f"执行失败：{e}"}


def result_check(state: State) -> State:
    if state["error"]:
        print(f"[结果校验] 失败：{state['error']}")
    elif not state["rows"]:
        print("[结果校验] 空/异常：没有查到数据")
        return {"error": "结果为空"}
    else:
        print(f"[结果校验] 通过：{len(state['rows'])} 行")
    return {}


def route_result(state: State) -> str:
    if state["error"] == "结果为空":
        return "空/异常"
    if state["error"]:
        return "失败_结果"
    return "自然语言回答"


def empty_result(state: State) -> State:
    print("[空/异常] 结果为空，放宽查询条件后重试")
    return {"error": "结果为空",
            "note": "原查询结果为空，已放宽条件重试",
            "retry": state["retry"] + 1}


def failed_sql(state: State) -> State:
    print(f"[失败_SQL校验] {state['error']}，重新生成 SQL")
    return {"error": state["error"],
            "note": f"SQL 校验失败：{state['error']}，已重新生成",
            "retry": state["retry"] + 1}


def failed_result(state: State) -> State:
    print(f"[失败_结果] {state['error']}，重新生成 SQL")
    return {"error": state["error"],
            "note": f"执行失败：{state['error']}，已重新生成",
            "retry": state["retry"] + 1}


def natural_answer(state: State) -> State:
    if state["intent"] == "数据修改":
        answer = "当前工具是只读的，只能执行 SELECT 查询。"
    elif not state["allowed"]:
        answer = "抱歉，当前角色没有查询权限。"
    elif state["intent"] == "闲聊":
        answer = "你好，我是 SQL 查询助手，可以查 departments / employees 两张表。"
    elif state["rows"]:
        header = "、".join(state["columns"])
        body = "；".join(" | ".join(str(v) for v in row) for row in state["rows"])
        answer = f"查询到 {len(state['rows'])} 行（{header}）：{body}"
        if state["note"]:
            answer = f"{state['note']}。{answer}"
    else:
        answer = "没有查询到符合条件的数据。"

    print(f"[自然语言回答] {answer}")
    return {"answer": answer}


# 建图 

builder = StateGraph(State)

builder.add_node("用户问题", user_question)
builder.add_node("意图/权限校验", intent_check)
builder.add_node("Schema 检索", schema_search)
builder.add_node("SQL 生成", sql_generate)
builder.add_node("多层 SQL 校验", sql_validate)
builder.add_node("失败_SQL校验", failed_sql)
builder.add_node("EXPLAIN + 执行", explain_execute)
builder.add_node("结果校验", result_check)
builder.add_node("空/异常", empty_result)
builder.add_node("失败_结果", failed_result)
builder.add_node("自然语言回答", natural_answer)

builder.add_edge(START, "用户问题")
builder.add_edge("用户问题", "意图/权限校验")
builder.add_conditional_edges("意图/权限校验", route_intent,
                              ["Schema 检索", "自然语言回答"])
builder.add_edge("Schema 检索", "SQL 生成")
builder.add_edge("SQL 生成", "多层 SQL 校验")
builder.add_conditional_edges("多层 SQL 校验", route_sql_check,
                              ["EXPLAIN + 执行", "失败_SQL校验"])
builder.add_edge("失败_SQL校验", "SQL 生成")
builder.add_edge("EXPLAIN + 执行", "结果校验")
builder.add_conditional_edges("结果校验", route_result,
                              ["自然语言回答", "空/异常", "失败_结果"])
builder.add_edge("空/异常", "SQL 生成")
builder.add_edge("失败_结果", "SQL 生成")
builder.add_edge("自然语言回答", END)

graph = builder.compile()


def main():
    scenarios = [
        ("统计每个部门的平均工资", "analyst"),
        ("查询工资大于 50000 的员工", "analyst"),
        ("查询 orders 表里的订单", "analyst"),
        ("删除工资最低的员工", "admin"),
        ("你好", "analyst"),
        ("查询所有员工工资", "guest"),
    ]

    for question, role in scenarios:
        print("\n" + "=" * 70)
        state = {
            "question": question,
            "role": role,
            "intent": "",
            "allowed": True,
            "schema": "",
            "sql": "",
            "check_log": [],
            "plan": "",
            "columns": [],
            "rows": [],
            "error": "",
            "note": "",
            "retry": 0,
            "answer": "",
        }
        result = graph.invoke(state)
        print(f"最终回答：{result['answer']}")


if __name__ == "__main__":
    main()
