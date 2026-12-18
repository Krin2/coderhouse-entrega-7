"""Nodo de aprobación humana: pausa, reanuda y no ejecuta nada sin aprobación."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import load_settings
from app.graph import build_graph
from app.hitl import build_proposal, requests_action
from app.state import initial_state
from tests.fakes import call, report, scripted
from tests.scenarios import analysis, decide, research

SETTINGS = load_settings({})
ORDER_QUERY = "Analiza las ventas de la Aroma X y genera una orden de reposición de 100 unidades."
THREAD = {"configurable": {"thread_id": "t1"}}


@pytest.fixture(autouse=True)
def no_web_search(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def critical_model(product="Cafetera Aroma X", quantity=100):
    return scripted(
        decide("research"),
        *research(),
        decide("analyst"),
        *analysis("486 - 410", "Se vendieron 76 unidades más."),
        decide("synthesize"),
        AIMessage("Las ventas subieron 76 unidades [VEN-AROMA]."),
        call("OrderProposal", product=product, quantity=quantity, rationale="Crecen las ventas."),
    )


def test_detects_requests_to_execute_an_order():
    assert requests_action(ORDER_QUERY)
    assert requests_action("Crea un pedido al proveedor de la Aroma X")
    assert not requests_action("¿Conviene ampliar el stock de la Aroma X?")


def test_proposal_cost_is_computed_in_code():
    proposal = build_proposal("cafetera aroma x", 100, "motivo")
    assert proposal["total_cost_usd"] == 6800.0  # 100 × 68 USD del corpus
    assert build_proposal("Producto Inventado", 10, "x") is None
    assert build_proposal("Cafetera Aroma X", 0, "x") is None


def test_graph_pauses_before_executing_and_resumes_when_approved():
    graph = build_graph(critical_model(), SETTINGS, MemorySaver())

    paused = graph.invoke(initial_state(ORDER_QUERY), THREAD)

    (interruption,) = paused["__interrupt__"]
    assert interruption.value["proposal"]["total_cost_usd"] == 6800.0
    assert graph.get_state(THREAD).next == ("approval",)
    assert not paused["order"]  # nada se ejecutó mientras esperaba

    done = graph.invoke(Command(resume={"approved": True, "comment": "ok"}), THREAD)

    assert done["order"]["status"] == "EMITIDA"
    assert done["order"]["order_id"] in done["final_answer"]


def test_rejection_executes_nothing():
    graph = build_graph(critical_model(), SETTINGS, MemorySaver())
    graph.invoke(initial_state(ORDER_QUERY), THREAD)

    done = graph.invoke(Command(resume={"approved": False, "comment": "Presupuesto"}), THREAD)

    assert not done["order"]
    assert "rechazada" in done["final_answer"]
    assert "Presupuesto" in done["final_answer"]


def test_invalid_resume_value_counts_as_rejection():
    graph = build_graph(critical_model(), SETTINGS, MemorySaver())
    graph.invoke(initial_state(ORDER_QUERY), THREAD)

    done = graph.invoke(Command(resume="sí"), THREAD)

    assert not done["order"]


def test_invalid_proposal_ends_without_pausing():
    graph = build_graph(critical_model(product="Cosa Inexistente"), SETTINGS, MemorySaver())

    done = graph.invoke(initial_state(ORDER_QUERY), THREAD)

    assert "__interrupt__" not in done
    assert "No se generó la orden" in done["final_answer"]


def test_plain_recommendation_never_pauses():
    model = scripted(
        decide("research"),
        *research(),
        decide("analyst"),
        *analysis("486 - 410", "Se vendieron 76 unidades más."),
        decide("synthesize"),
        AIMessage("Las ventas subieron 76 unidades [VEN-AROMA]."),
    )
    graph = build_graph(model, SETTINGS, MemorySaver())

    done = graph.invoke(initial_state("¿Conviene ampliar el stock de la Aroma X?"), THREAD)

    assert "__interrupt__" not in done
    assert done["task_completed"] and not done["order"]
