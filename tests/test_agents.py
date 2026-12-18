import json

import pytest
from langgraph.graph.message import add_messages

from app.agents.analyst_agent import make_analyst_node
from app.agents.research_agent import make_research_node
from app.state import initial_state
from tests.fakes import call, report, scripted


@pytest.fixture(autouse=True)
def no_web_search(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def state(**changes) -> dict:
    base = initial_state("¿Conviene ampliar el stock de la Aroma X?")
    history = [("user", "consulta vieja"), ("assistant", "respuesta vieja")]
    base["messages"] = add_messages([], history + base["messages"])
    return {**base, "instruction": "Busca las ventas", "step_count": 1, **changes}


def only(result: dict) -> dict:
    (contribution,) = result["contributions"]
    return contribution


def test_research_records_tool_calls_and_rejects_invented_sources():
    model = scripted(
        call("buscar_corpus", consulta="ventas cafetera Aroma X"),
        report("Ventas: 486", ["VEN-AROMA", "INVENTADO"]),
    )
    contribution = only(make_research_node(model)(state()))

    assert contribution["status"] == "ok"
    assert contribution["sources"] == ["VEN-AROMA"]
    assert contribution["tool_calls"][0].startswith("buscar_corpus(")
    assert "486" in contribution["tool_results"][0]
    assert model.tool_names == ["buscar_corpus", "SpecialistReport"]


def test_specialist_receives_instruction_but_not_history():
    model = scripted(report("nada", [], missing="ventas"))
    contribution = only(make_research_node(model)(state()))

    sent = " ".join(m.text for m in model.received[0])
    assert "Busca las ventas" in sent and "Aroma X" in sent
    assert "consulta vieja" not in sent and "respuesta vieja" not in sent
    assert contribution["status"] == "needs_data"
    assert "FALTA: ventas" in contribution["output"]


def test_report_without_evidence_is_not_ok():
    contribution = only(make_research_node(scripted(report("486", ["VEN-AROMA"])))(state()))
    assert contribution["status"] == "error"
    assert contribution["sources"] == []


def test_analyst_uses_research_documents_and_its_own_tools():
    documents = json.dumps([{"id": "VEN-AROMA", "contenido": "410 y 486"}])
    research = {
        "agent": "research",
        "step": 1,
        "instruction": "i",
        "output": "resumen",
        "sources": ["VEN-AROMA"],
        "tool_calls": [],
        "tool_results": [documents],
        "status": "ok",
    }
    model = scripted(
        call("calcular", expresion="(486 - 410) / 410 * 100"),
        report("Creció 18.54 %", ["VEN-AROMA"]),
    )
    contribution = only(make_analyst_node(model)(state(contributions=[research], step_count=2)))

    assert contribution["status"] == "ok"
    assert contribution["step"] == 2
    assert contribution["tool_results"][0].endswith("= 18.5366")
    assert "VEN-AROMA" in model.received[0][-1].text
    assert "buscar_corpus" not in model.tool_names


def test_analyst_revision_keeps_previous_evidence():
    previous = {
        "agent": "analyst",
        "step": 1,
        "instruction": "i",
        "output": "Creció 18.54 %",
        "sources": [],
        "tool_calls": [],
        "tool_results": ["x = 18.5366"],
        "status": "ok",
    }
    research = {**previous, "agent": "research", "tool_results": [json.dumps([{"id": "VEN-AROMA"}])]}
    model = scripted(report("Creció 18.54 %", ["VEN-AROMA"]))
    contribution = only(make_analyst_node(model)(state(contributions=[research, previous])))

    assert contribution["status"] == "ok"
    assert contribution["tool_results"] == ["x = 18.5366"]


def test_agent_that_never_reports_is_cut_off():
    model = scripted(*[call("buscar_corpus", consulta="ventas") for _ in range(30)])
    contribution = only(make_research_node(model)(state()))
    assert contribution["status"] == "error"
    assert "agotó" in contribution["output"]
