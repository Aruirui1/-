import os
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, dynamic_prompt, wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command


API_KEY = os.getenv("API_KEY")
ds_model = ChatOpenAI(
    model=os.getenv("MODEL_NAME", "deepseek-flash"),
    api_key=API_KEY or "ollama",
    base_url=os.getenv("MODEL_BASE_URL", "https://api.deepseek.com"),
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
REMINDER = "<reminder>Update your todos.</reminder>"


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


class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="pending 未进行，in_progress 正在进行，completed 完成"
    )


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        content = str(todo.get("content", "")).strip()
        status = str(todo.get("status", PENDING)).strip()
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if status not in (PENDING, RUNNING, DONE):
            raise ValueError(f"todos[{index}] has invalid status '{status}'")
        validated.append({"content": content, "status": status})

    if sum(item["status"] == RUNNING for item in validated) > 1:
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


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {"messages": [ToolMessage(content=text, tool_call_id=tool_call_id)], **state_update}
    return Command(update=update)


@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    return _reply(render_todos(validated), tool_call_id, todos=validated)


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
        return _reply("Error: prompt is required", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


class DuoState(TypedDict):
    messages: Annotated[list, add_messages]
    todos: list[dict]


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


# 中间件 1：每次调模型前，把最新任务列表拼进系统提示词
@dynamic_prompt
def todo_prompt(request) -> str:
    todos = list(request.state.get("todos") or [])
    return f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(todos)}"


# 中间件 2：连续 3 轮工具调用没有 todo_write，就插一条提醒
class TodoReminder(AgentMiddleware):
    def before_model(self, state, runtime) -> dict | None:
        rounds = 0
        for message in reversed(state.get("messages") or []):
            if isinstance(message, ToolMessage):
                if message.name == "todo_write":
                    break
                rounds += 1

        last = (state.get("messages") or [None])[-1]
        if rounds < 3 or isinstance(last, HumanMessage):
            return None
        return {"messages": [HumanMessage(content=REMINDER)]}


# 中间件 3：task 执行前检查任务列表
@wrap_tool_call
def task_guard(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    if request.tool_call["name"] == "task":
        todos = list(request.state.get("todos") or [])
        if sum(item.get("status") == RUNNING for item in todos) != 1:
            return ToolMessage(
                content="先且只把一项任务标为 in_progress，再调用 task。",
                name="task",
                tool_call_id=request.tool_call["id"],
            )
    return handler(request)


# 从智能体：只给查天气、算数，不给 task / todo_write
worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
    name="worker",
)

# 主智能体：create_agent 自带“模型 -> 工具 -> 模型”循环，中间件套在外面
master_agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    state_schema=DuoState,
    middleware=[todo_prompt, TodoReminder(), task_guard],
    name="master",
)


NODE = {"model": "master", "tools": "tools"}


def main():
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {"messages": [HumanMessage(content=question)], "todos": []},
        stream_mode="updates",
    ):
        for node, update in event.items():
            if not isinstance(update, dict):
                continue
            if update.get("todos"):
                print(f"\n[{NODE.get(node, node)}]")
                print(render_todos(update["todos"]))
            elif update.get("messages"):
                content = str(update["messages"][-1].content).strip()
                if content:
                    print(f"\n[{NODE.get(node, node)}] {content}")


if __name__ == "__main__":
    main()
