from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from langchain_core.tools import tool

from langgraph.graph import StateGraph,START,END


# 覆写 reducer：新值直接覆盖旧值，主图/子图随时都能重写同一个结果
def overwrite(old, new):
    return new


# 工具结果用 dict 存：同一个工具再返回一次就覆写旧值，不会越堆越多
def merge_tool_results(old: dict, new: dict) -> dict:
    return {**old, **new}


class LookupInput(BaseModel):
    keyword: str = Field(description="要查询的信息")


@tool(args_schema=LookupInput)
def lookup(keyword: str) -> str:
    """模拟查询工具，返回中间结果"""
    data = {
        "订单": "A1001 已付款，等待发货",
        "物流": "已到达成都分拨中心",
        "库存": "还剩 12 件",
        "价格": "当前售价 99 元",
    }
    return data.get(keyword, f"没有查到 {keyword}")


# 子图（从图）的state：result 和 tool_results 都和主图共享
class SubState(TypedDict):
    result: Annotated[str, overwrite]
    tool_results: Annotated[dict[str, str], merge_tool_results]


def node_r1(state: SubState) -> SubState:
    info = lookup.invoke({"keyword": "库存"})
    print(f"[子图] node_r1 工具返回：{info}，覆写 result")
    return {"result": f"子图：{info}", "tool_results": {"库存": info}}

def node_r2(state: SubState) -> SubState:
    info = lookup.invoke({"keyword": "价格"})
    print(f"[子图] node_r2 工具返回：{info}，覆写 result")
    return {"result": f"子图：{info}", "tool_results": {"价格": info}}


sub_graph = StateGraph(SubState)

sub_graph.add_node("node_r1", node_r1)
sub_graph.add_node("node_r2", node_r2)

sub_graph.add_edge(START, "node_r1")
sub_graph.add_edge("node_r1", "node_r2")
sub_graph.add_edge("node_r2", END)


# 编译后的子图就可以当节点用
sub_graph = sub_graph.compile()


#主图（主）

class State(TypedDict):
    result: Annotated[str, overwrite]                            # 主从共享结果：后写覆盖先写
    tool_results: Annotated[dict[str, str], merge_tool_results]  # 中间工具结果：按工具名覆写/合并


def node_01(state: State) -> State:
    info = lookup.invoke({"keyword": "订单"})
    print(f"[主图] node_01 工具返回：{info}，覆写 result")
    return {"result": f"主图：{info}", "tool_results": {"订单": info}}

def node_l1(state: State) -> State:
    info = lookup.invoke({"keyword": "物流"})
    print(f"[主图] node_l1 工具返回：{info}，覆写 result")
    return {"result": f"主图：{info}", "tool_results": {"物流": info}}

def node_02(state: State) -> State:
    # 主图汇总：按固定顺序读取所有中间工具结果，重新覆写最终结果
    order = ["订单", "物流", "库存", "价格"]
    summary = "；".join(
        f"{key}：{state['tool_results'][key]}"
        for key in order
        if key in state["tool_results"]
    )
    result = f"最终结果：{summary}"
    print(f"[主图] node_02 根据中间工具结果覆写 result：{state['result']} -> {result}")
    return {"result": result}


main_graph = StateGraph(State)

main_graph.add_node("node_01", node_01)
main_graph.add_node("node_l1", node_l1)
main_graph.add_node("sub_graph", sub_graph)   # 子图整体作为主图的一个节点
main_graph.add_node("node_02", node_02)

main_graph.add_edge(START, "node_01")
main_graph.add_edge("node_01", "node_l1")     # 左分支
main_graph.add_edge("node_01", "sub_graph")   # 右分支，进去就是子图的 node_r1
main_graph.add_edge("node_l1", "node_02")
main_graph.add_edge("sub_graph", "node_02")   # 子图跑完 node_r2，再回到主图 node_02
main_graph.add_edge("node_02", END)


main_graph_compiled = main_graph.compile()


if __name__ == "__main__":
    result = main_graph_compiled.invoke({"result": "", "tool_results": {}})
    print(result)
