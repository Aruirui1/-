### 子图

from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from operator import add



# 子图的state
class SubState(TypedDict):
    foo: Annotated[list[int],add]


def node_r1(state: SubState) -> SubState:
    print("[子图] node_r1")
    return {"foo": [state["foo"][-1] + 1]}

def node_r2(state: SubState) -> SubState:
    print("[子图] node_r2")
    return {"foo": [state["foo"][-1] + 2]}


sub_graph = StateGraph(SubState)

sub_graph.add_node("node_r1", node_r1)
sub_graph.add_node("node_r2", node_r2)

sub_graph.add_edge(START, "node_r1")
sub_graph.add_edge("node_r1", "node_r2")
sub_graph.add_edge("node_r2", END)


# 编译后的子图就可以当节点用
sub_graph = sub_graph.compile()


#主图

class State(TypedDict):
    foo: Annotated[list[int],add]


def node_01(state: State) -> State:
    print("[主图] node_01")
    return {"foo": [state["foo"][-1] + 1]}

def node_l1(state: State) -> State:
    print("[主图] node_l1")
    return {"foo": [state["foo"][-1] + 5]}

def node_02(state: State) -> State:
    print("[主图] node_02")
    return {"foo": [state["foo"][-1] + 10]}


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
    print(main_graph_compiled.invoke({"foo": [1]}))
