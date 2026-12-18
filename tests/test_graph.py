from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from app.agents.supervisor import apply_guards
from app.agents.validator import check_answer, unsupported_numbers
from app.config import load_settings
from app.graph import build_graph
from app.state import initial_state
from tests.fakes import call, report, scripted

SETTINGS = load_settings({})


@pytest.fixture(autouse=True)
def no_web_search(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def made(agent: str, status: str = "ok", results: tuple = ("x",)) -> dict:
    return {"agent": agent, "status": status, "tool_results": list(results)}


def decide(next_agent: str):
    return call("Decision", review="r", next_agent=next_agent, instruction="haz tu parte")


def test_readme_diagram_matches_the_graph():
    diagram = build_graph(scripted(), SETTINGS).get_graph().draw_mermaid()
    readme = Path(__file__).parent.parent.joinpath("README.md").read_text(encoding="utf-8")
    assert diagram.strip() in readme


def test_topology():
    edges = {(e.source, e.target) for e in build_graph(scripted(), SETTINGS).get_graph().edges}
    assert edges == {
        ("__start__", "supervisor"),
        ("supervisor", "research"),
        ("supervisor", "analyst"),
        ("supervisor", "synthesizer"),
        ("research", "supervisor"),
        ("analyst", "supervisor"),
        ("synthesizer", "validator"),
        ("validator", "supervisor"),
        ("validator", "__end__"),
        ("validator", "propose_action"),
        ("propose_action", "approval"),
        ("propose_action", "__end__"),
        ("approval", "execute_action"),
        ("execute_action", "__end__"),
    }


@pytest.mark.parametrize(
    ("contributions", "proposal", "expected"),
    [
        ([], "synthesize", "research"),
        ([made("research")], "synthesize", "analyst"),
        ([made("research", "error", ())], "analyst", "research"),
        ([made("research"), made("analyst", "needs_data")], "synthesize", "research"),
        ([made("research"), made("analyst"), made("research")], "synthesize", "analyst"),
        ([made("research"), made("analyst")], "synthesize", "synthesize"),
        (
            [
                made("research", "needs_data"),
                made("analyst", "needs_data"),
                made("research", "needs_data"),
            ],
            "synthesize",
            "synthesize",
        ),
    ],
)
def test_guards(contributions, proposal, expected):
    assert apply_guards(contributions, proposal, 2, SETTINGS) == (expected, "")


def test_guards_stop_after_revisions():
    contributions = [made("research")] + [made("analyst", "error")] * 3
    route, warning = apply_guards(contributions, "analyst", 5, SETTINGS)
    assert route == "synthesize"
    assert "revisiones" in warning


def test_web_sources_can_be_cited():
    url = "https://ejemplo.com/cafe-2031_(guia)"
    state = initial_state("precio del café")
    state["contributions"] = [{"agent": "research", "sources": [url], "tool_results": ["vale 250"]}]

    assert check_answer(f"Vale 250 [{url}].", state) == []
    assert "nadie consultó" in str(check_answer(f"Vale 250 [{url}] [https://otra.com/x].", state))
    assert "no cita ninguna fuente" in str(check_answer("Vale 250.", state))


def test_unsupported_numbers():
    evidence = "486 / 90 * 45 = 243.0; variación 18.5366; total 1571"
    assert unsupported_numbers("Creció 18,54 % (19 %), 243 de 1.571 [RES-AROMA-3]", evidence) == []
    assert unsupported_numbers("Déficit de 103 unidades", evidence) == ["103"]


def test_full_flow():
    model = scripted(
        decide("research"),
        call("buscar_corpus", consulta="ventas cafetera Aroma X"),
        report("486 unidades", ["VEN-AROMA"]),
        decide("analyst"),
        call("calcular", expresion="486 - 410"),
        report("76 más", ["VEN-AROMA"]),
        decide("synthesize"),
        AIMessage("Vendió 76 más [VEN-AROMA]."),
    )
    graph = build_graph(model, SETTINGS)
    nodes = [n for chunk in graph.stream(initial_state("¿Cómo van las ventas de la Aroma X?"), stream_mode="updates") for n in chunk]

    assert nodes == ["supervisor", "research", "supervisor", "analyst", "supervisor", "synthesizer", "validator"]