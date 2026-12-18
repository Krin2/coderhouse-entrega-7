"""Grafo jerárquico del módulo 6 + nodos de acción crítica con aprobación humana.

El Supervisor delega y todos los especialistas vuelven a él. Cuando la respuesta queda
validada y el usuario pidió ejecutar una orden, el flujo pasa por `propose_action`,
`approval` (interrupt) y `execute_action`. El checkpointer (Redis en producción) guarda
el estado en cada paso, así la pausa sobrevive a reinicios del worker.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agents.analyst_agent import make_analyst_node
from app.agents.research_agent import make_research_node
from app.agents.supervisor import make_supervisor_node
from app.agents.synthesizer import make_synthesizer_node
from app.agents.validator import make_validator_node
from app.config import Settings, load_settings
from app.hitl import (
    approval,
    execute_action,
    make_propose_node,
    route_after_proposal,
    route_after_validator,
)
from app.state import OrchestratorState


def route_from_supervisor(
    state: OrchestratorState,
) -> Literal["research", "analyst", "synthesize"]:
    return state["next_agent"]


def build_graph(
    model: BaseChatModel | None = None,
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compila el orquestador. Sin argumentos usa la configuración del entorno y OpenAI.

    `checkpointer` es obligatorio para que `interrupt()` pueda pausar y reanudar.
    """
    settings = settings or load_settings()
    if model is None:
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=settings.model)

    builder = StateGraph(OrchestratorState)
    builder.add_node("supervisor", make_supervisor_node(model, settings))
    builder.add_node("research", make_research_node(model))
    builder.add_node("analyst", make_analyst_node(model))
    builder.add_node("synthesizer", make_synthesizer_node(model))
    builder.add_node("validator", make_validator_node(settings))
    builder.add_node("propose_action", make_propose_node(model))
    builder.add_node("approval", approval)
    builder.add_node("execute_action", execute_action)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"research": "research", "analyst": "analyst", "synthesize": "synthesizer"},
    )
    builder.add_edge("research", "supervisor")
    builder.add_edge("analyst", "supervisor")
    builder.add_edge("synthesizer", "validator")
    builder.add_conditional_edges(
        "validator",
        route_after_validator,
        {"supervisor": "supervisor", "propose_action": "propose_action", "__end__": END},
    )
    builder.add_conditional_edges(
        "propose_action", route_after_proposal, {"approval": "approval", "__end__": END}
    )
    builder.add_edge("approval", "execute_action")
    builder.add_edge("execute_action", END)
    return builder.compile(checkpointer=checkpointer).with_config(
        recursion_limit=settings.recursion_limit
    )
