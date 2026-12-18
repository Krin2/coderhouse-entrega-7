"""Recorridos completos del grafo: camino feliz, rechazo con reintento y límites."""

import pytest
from langchain_core.messages import AIMessage

from app.config import load_settings
from app.graph import build_graph
from app.state import initial_state
from tests import scenarios
from tests.fakes import scripted

SETTINGS = load_settings({})


@pytest.fixture(autouse=True)
def no_web_search(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def play(model, settings=SETTINGS, feedbacks: list | None = None) -> tuple[list[str], dict]:
    """Nodos visitados y estado final."""
    nodes, final = [], {}
    graph = build_graph(model, settings)
    for mode, chunk in graph.stream(
        initial_state(scenarios.QUERY), stream_mode=["updates", "values"]
    ):
        if mode == "updates":
            nodes += chunk
            if feedbacks is not None and "supervisor" in chunk:
                feedbacks.append(chunk["supervisor"].get("feedback", ""))
        else:
            final = chunk
    assert next(model.messages, None) is None, "quedaron respuestas del guion sin usar"
    return nodes, final


def agents_of(state: dict) -> list[str]:
    return [c["agent"] for c in state["contributions"]]


def test_happy_path():
    nodes, state = play(scenarios.happy_path())

    assert nodes == [
        "supervisor",
        "research",
        "supervisor",
        "analyst",
        "supervisor",
        "synthesizer",
        "validator",
    ]
    assert agents_of(state) == ["research", "analyst", "synthesizer"]
    assert state["task_completed"] and not state["warnings"]
    assert state["messages"][-1].content == state["final_answer"]


def test_rejected_answer_goes_back_to_the_analyst():
    nodes, state = play(scenarios.rejected_then_fixed())

    first_check = nodes.index("validator")
    assert nodes[first_check + 1 :] == [
        "supervisor",
        "analyst",
        "supervisor",
        "synthesizer",
        "validator",
    ]
    assert state["revisions"] == {"analyst": 1}
    assert state["final_answer"] == "Las ventas subieron 18,54 % [VEN-AROMA]."
    assert len(state["messages"]) == 2  # el borrador rechazado no llega al usuario


def test_exhausted_revisions_end_with_warning():
    feedbacks = []
    _, state = play(scenarios.analyst_never_satisfied(), feedbacks=feedbacks)

    assert agents_of(state) == ["research", "analyst"] * 3 + ["synthesizer"]
    assert state["revisions"] == {"research": 2, "analyst": 2}
    assert "Guarda: se cambia synthesize por research" in "\n".join(feedbacks)
    assert state["task_completed"]
    assert "agotó sus 2 revisiones" in state["final_answer"]


def test_invalid_draft_is_delivered_flagged_after_retries():
    nodes, state = play(scenarios.draft_never_valid())

    assert nodes.count("validator") == 3
    assert state["task_completed"]
    assert "sin superar la validación" in state["final_answer"]


def test_step_limit_closes_without_asking_the_model():
    model = scripted(
        scenarios.decide("research"),
        *scenarios.research(),
        scenarios.decide("analyst"),
        *scenarios.analysis("486 - 410", "76 unidades más."),
        AIMessage("76 unidades más [VEN-AROMA]."),  # en el paso 3 no hay Decision
    )
    _, state = play(model, load_settings({"MAX_STEPS": "3", "RECURSION_LIMIT": "10"}))

    assert state["step_count"] == 3
    assert "límite de 3 pasos" in state["final_answer"]
