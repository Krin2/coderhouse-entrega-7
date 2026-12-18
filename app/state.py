"""Estado compartido del grafo.

Cada especialista agrega un `Contribution` a `contributions`, así queda registrado
quién aportó qué. Los campos con reducer (`operator.add`) acumulan; el resto se
reemplaza en cada actualización.
"""

import operator
from typing import Annotated, Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import MessagesState
from typing_extensions import TypedDict

AgentName = Literal["research", "analyst", "synthesizer"]
Route = Literal["research", "analyst", "synthesize"]
Status = Literal["ok", "needs_data", "error"]


class Contribution(TypedDict):
    """Aporte de un agente."""

    agent: AgentName
    step: int
    instruction: str
    output: str
    sources: list[str]
    tool_calls: list[str]
    tool_results: list[str]  # evidencia para validar las cifras de la respuesta final
    status: Status


class OrchestratorState(MessagesState):
    """Estado del orquestador. `messages` viene de `MessagesState`."""

    next_agent: Route
    instruction: str
    contributions: Annotated[list[Contribution], operator.add]
    feedback: str
    step_count: int
    revisions: dict[str, int]
    warnings: Annotated[list[str], operator.add]
    final_answer: str
    task_completed: bool
    proposal: dict | None  # acción crítica propuesta (orden de reposición)
    approval: dict | None  # decisión humana: {"approved": bool, "comment": str}
    order: dict | None  # orden ejecutada tras la aprobación


def initial_state(query: str) -> OrchestratorState:
    """Estado de partida para una solicitud del usuario."""
    return {
        "messages": [HumanMessage(query)],
        "next_agent": "research",
        "instruction": "",
        "contributions": [],
        "feedback": "",
        "step_count": 0,
        "revisions": {},
        "warnings": [],
        "final_answer": "",
        "task_completed": False,
        "proposal": None,
        "approval": None,
        "order": None,
    }


def contributions_from(state: OrchestratorState, agent: AgentName) -> list[Contribution]:
    """Aportes de un agente, en el orden en que llegaron."""
    return [c for c in state["contributions"] if c["agent"] == agent]
