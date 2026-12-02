from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver



class State(TypedDict):
    messages: Annotated[list, add_messages]  # 消息列表，新消息自动追加


class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """两个数相加"""
    return a + b


tools = [get_weather, add]


model = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")
model_with_tools = model.bind_tools(tools)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个ai助手。查天气时必须调用 get_weather，"
               "计算两个数相加时必须调用 add，不要自己心算。"),
    MessagesPlaceholder(variable_name="history"),
])


def call_model(state: State):
    chain = prompt | model_with_tools
    response = chain.invoke({"history": state["messages"]})
    return {"messages": [response]}


def condition_edge(state: State):
    if state["messages"][-1].tool_calls:
        return "tools"  # 还有工具要调用，继续循环
    return END          # 没有工具调用，结束这一轮



builder = StateGraph(State)

builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", condition_edge, ["tools", END])
builder.add_edge("tools", "agent")  # 工具执行完回到 agent，让模型根据结果继续回答

memory = InMemorySaver()  # 记忆：保存每一轮的完整上下文
graph = builder.compile(checkpointer=memory)



def print_turn(user_input: str, config: dict):
    '''执行一轮对话，并把工具调用过程打印出来'''
    inputs = {"messages": [HumanMessage(content=user_input)]}

    # stream_mode="values"：每执行完一个节点就返回一次完整状态，方便看到 tool_loop 的过程
    for chunk in graph.stream(inputs, config=config, stream_mode="values"):
        message = chunk["messages"][-1]

        if isinstance(message, HumanMessage):
            continue  # 跳过刚输入的这条用户消息

        if isinstance(message, ToolMessage):
            print(f"[tools] 工具返回: {message.content}")
        elif message.tool_calls:
            for call in message.tool_calls:
                print(f"[agent] 调用工具: {call['name']}  参数: {call['args']}")
        else:
            print(f"AI: {message.content}")


def main():
    config = {"configurable": {"thread_id": "user-1"}}  # 同一个 thread_id 共享记忆

    print("输入 exit 退出")
    while True:
        user_input = input("你: ").strip()

        if user_input == "exit":
            break

        print_turn(user_input, config)


if __name__ == "__main__":
    main()
