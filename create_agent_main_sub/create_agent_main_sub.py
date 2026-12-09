import os
import time
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command


try:
    from dotenv import load_dotenv

    load_dotenv()  
except ImportError:
    pass

API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "deepseek-flash")
MODEL_BASE_URL = os.getenv("MODEL_BASE_URL", "https://api.deepseek.com")

ds_model = ChatOpenAI(
    model=MODEL_NAME,
    api_key=API_KEY or "ollama",  
    base_url=MODEL_BASE_URL,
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
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated)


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
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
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

REMINDER = "<reminder>Update your todos.</reminder>"


# 中间件 1：动态系统提示词
@dynamic_prompt
def master_prompt(request: ModelRequest) -> str:
    """每次调模型前重新生成系统提示词，把当前任务列表带进去。"""
    todos = list(request.state.get("todos") or [])
    return f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(todos)}"


# 中间件 2：todo 提醒
class TodoReminder(AgentMiddleware):
    """连续 3 轮工具调用都没有 todo_write，就在下次调模型前插一条提醒。

    原来是在 tools() 节点里手工维护 rounds_since_todo 计数器，
    现在改成中间件：每轮调模型前扫一遍消息，数最后一条 todo_write 之后有几个工具结果。
    这样 state 里不用再多存一个计数字段。
    """

    def before_model(self, state, runtime) -> dict | None:
        messages = state.get("messages") or []

        rounds = 0
        for message in reversed(messages):
            if not isinstance(message, ToolMessage):
                continue
            if message.name == "todo_write":
                break
            rounds += 1

        if rounds < 3:
            return None

        last = messages[-1] if messages else None
        if isinstance(last, HumanMessage) and REMINDER in str(last.content):
            return None  

        print(f"[todo 提醒] 连续 {rounds} 轮没有更新任务列表，插入提醒")
        return {"messages": [HumanMessage(content=REMINDER)]}


# 中间件 3：模型调用失败重试
@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    """模型调用失败时最多重试 3 次，3 次都失败才把异常抛出去。"""
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as exc:
            print(f"[模型重试] 第 {attempt + 1} 次失败：{exc}")
            if attempt == 2:
                raise


# 中间件 4：工具调用耗时
@wrap_tool_call
def log_tool_call(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """在工具执行前后打点，打印每次工具调用的耗时。"""
    name = request.tool_call["name"]
    start = time.time()
    result = handler(request)
    print(f"  [工具] {name} 用时 {time.time() - start:.2f}s")
    return result


# 中间件 5：task 执行前的守卫
@wrap_tool_call
def task_guard(
    request: ToolCallRequest,
    handler: Callable[[ToolCallRequest], ToolMessage | Command],
) -> ToolMessage | Command:
    """task 执行前检查任务列表：必须恰好有一个 in_progress，否则直接把错误回给模型。"""
    if request.tool_call["name"] != "task":
        return handler(request)

    todos = list((request.state or {}).get("todos") or [])
    running = [item for item in todos if item.get("status") == RUNNING]

    if len(running) == 1:
        return handler(request)

    if not running:
        text = "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。"
    else:
        text = "in_progress 的任务超过一个，无法执行。"
    print(f"[task 拦截] {text}")
    return ToolMessage(content=text, name="task", tool_call_id=request.tool_call["id"])


# 从智能体：只带查天气、算数两个工具，不给 task / todo_write
worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
    middleware=[retry_model, log_tool_call],
    name="worker",
)


# 主智能体：create_agent 自带 "模型 -> 工具 -> 模型" 循环，中间件按顺序套在外面
master_agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    system_prompt=MASTER_PROMPT,
    state_schema=DuoState,
    middleware=[
        master_prompt,      # 1. 系统提示词带任务列表
        TodoReminder(),     # 2. 3 轮没写 todo 就提醒
        retry_model,        # 3. 模型失败重试
        log_tool_call,      # 4. 打印工具调用
        task_guard,         # 5. task 前检查 in_progress
    ],
    name="master",
)


NODE_LABEL = {
    "model": "master",
    "tools": "tools",
    "TodoReminder.before_model": "todo 提醒",
}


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


def main():
    # 没配 key 又连 deepseek 时，提前给个清楚的提示，别让模型调用报一堆 401
    if not API_KEY and "11434" not in MODEL_BASE_URL:
        raise SystemExit(
            "没有读到 API_KEY。请先设置环境变量 API_KEY，"
            "或者用 MODEL_NAME / MODEL_BASE_URL 把模型切到本地 Ollama。"
        )

    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    for event in master_agent.stream(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
        },
        stream_mode="updates",
    ):
        for node, update in event.items():
            if not update:
                continue  
            print(f"\n[{NODE_LABEL.get(node, node)}]")
            if not isinstance(update, dict):
                continue
            if "todos" in update:
                print(render_todos(update["todos"]))
            if update.get("messages"):
                _show(update["messages"][-1])


if __name__ == "__main__":
    main()
