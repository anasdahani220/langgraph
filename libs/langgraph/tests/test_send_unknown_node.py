"""A `Send` to a node that isn't in the graph raises instead of being dropped.

https://github.com/langchain-ai/langgraph/issues/9967
"""

import pytest
from typing_extensions import TypedDict

from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send


class State(TypedDict):
    x: int


def _send_from_edge():
    def router(state: State) -> list[Send]:
        return [Send("ghost", {"x": 1})]

    graph = StateGraph(State)
    graph.add_node("ok", lambda state: {"x": 99})
    graph.add_conditional_edges(START, router)
    graph.add_edge("ok", END)
    return graph.compile()


def _send_mixed_with_valid():
    def router(state: State) -> list[Send]:
        return [Send("ghost", {"x": 1}), Send("ok", {"x": 5})]

    graph = StateGraph(State)
    graph.add_node("ok", lambda state: {"x": state["x"] + 100})
    graph.add_conditional_edges(START, router)
    graph.add_edge("ok", END)
    return graph.compile()


def _send_from_command():
    def node(state: State) -> Command:
        return Command(goto=Send("ghost", {"x": 1}), update={"x": 5})

    graph = StateGraph(State)
    graph.add_node("n", node)
    graph.add_node("ok", lambda state: {"x": state["x"] + 100})
    graph.add_edge(START, "n")
    graph.add_edge("ok", END)
    return graph.compile()


BUILDERS = [_send_from_edge, _send_mixed_with_valid, _send_from_command]


@pytest.mark.parametrize("build", BUILDERS)
def test_send_to_unknown_node_raises(build) -> None:
    with pytest.raises(InvalidUpdateError, match="Invalid node name 'ghost'"):
        build().invoke({"x": 0})


@pytest.mark.anyio
@pytest.mark.parametrize("build", BUILDERS)
async def test_send_to_unknown_node_raises_async(build) -> None:
    with pytest.raises(InvalidUpdateError, match="Invalid node name 'ghost'"):
        await build().ainvoke({"x": 0})


def test_send_to_known_node_still_runs() -> None:
    def router(state: State) -> list[Send]:
        return [Send("ok", {"x": 5})]

    graph = StateGraph(State)
    graph.add_node("ok", lambda state: {"x": state["x"] + 100})
    graph.add_conditional_edges(START, router)
    graph.add_edge("ok", END)
    assert graph.compile().invoke({"x": 0}) == {"x": 105}
