from functools import partial

from langgraph.graph import END, START, StateGraph

from nodes import actor, check_result, finalize, observe, planner
from schemas import AgentState


def build_graph(model=None):
    graph = StateGraph(AgentState)
    graph.add_node("planner", partial(planner, model=model))
    graph.add_node("actor", actor)
    graph.add_node("observation", observe)
    graph.add_node("check", partial(check_result, model=model))
    graph.add_node("finalization", partial(finalize, model=model))
    graph.add_edge(START, "planner")
    graph.add_conditional_edges(
        "planner", lambda s: "check" if s.stop_reason or s.decision.action == "finish" else "actor",
        ["check", "actor"])
    graph.add_edge("actor", "observation")
    graph.add_conditional_edges("observation", lambda s: "check" if s.stop_reason else "planner",
                                ["check", "planner"])
    graph.add_edge("check", "finalization")
    graph.add_edge("finalization", END)
    return graph.compile()


def research(goal: str, max_steps: int = 5, model=None) -> AgentState:
    state = AgentState(goal=goal, max_steps=max_steps)
    result = build_graph(model).invoke(state, config={"recursion_limit": 3 * max_steps + 4,
                                                     "run_name": "research-assistant"})
    return AgentState.model_validate(result)
