from langgraph.graph import END, START, StateGraph

from app.state import OrchestratorState, contributions_from, initial_state


def contribution(agent: str, step: int) -> dict:
    return {
        "agent": agent,
        "step": step,
        "instruction": "i",
        "output": "o",
        "sources": [],
        "tool_calls": [],
        "tool_results": [],
        "status": "ok",
    }


def test_contributions_accumulate_across_nodes():
    builder = StateGraph(OrchestratorState)
    builder.add_node("research", lambda s: {"contributions": [contribution("research", 1)]})
    builder.add_node("analyst", lambda s: {"contributions": [contribution("analyst", 2)]})
    builder.add_edge(START, "research")
    builder.add_edge("research", "analyst")
    builder.add_edge("analyst", END)

    result = builder.compile().invoke(initial_state("consulta"))

    assert [c["agent"] for c in result["contributions"]] == ["research", "analyst"]
    assert [c["step"] for c in contributions_from(result, "analyst")] == [2]
    assert result["messages"][0].content == "consulta"
