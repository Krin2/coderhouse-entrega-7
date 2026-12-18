"""Sintetizador: redacta la respuesta final a partir de los aportes. Sin herramientas."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import user_query
from app.state import OrchestratorState, contributions_from

PROMPT = """Redactas la respuesta final para el dueño de una tienda, en español y en pocas líneas.

- Usa solo los aportes recibidos. Empieza por la conclusión.
- Cita los documentos entre corchetes con su `id`, por ejemplo [VEN-AROMA].
- Copia las cifras tal como aparecen; no hagas cuentas ni escribas cifras nuevas.
- Si hay advertencias o datos faltantes, dilo con claridad."""


def cited_sources(answer: str, state: OrchestratorState) -> list[str]:
    known = dict.fromkeys(s for c in state["contributions"] for s in c["sources"])
    return [s for s in known if f"[{s}]" in answer or s in answer]


def make_synthesizer_node(model: BaseChatModel):
    def synthesizer(state: OrchestratorState) -> dict:
        parts = [f"Solicitud del usuario: {user_query(state)}"]
        for agent, title in (("research", "Investigación"), ("analyst", "Análisis")):
            found = contributions_from(state, agent)
            if found:
                sources = ", ".join(found[-1]["sources"]) or "ninguna"
                parts.append(f"{title} (fuentes: {sources}):\n{found[-1]['output']}")
        if state["warnings"]:
            parts.append("Advertencias: " + " ".join(state["warnings"]))
        previous = contributions_from(state, "synthesizer")
        if previous:
            parts.append(
                f"Tu borrador anterior fue rechazado: {state['feedback']}\n{previous[-1]['output']}"
            )
        answer = model.invoke(
            [SystemMessage(PROMPT), HumanMessage("\n\n".join(parts))]
        ).text
        contribution = {
            "agent": "synthesizer",
            "step": state["step_count"],
            "instruction": state["instruction"],
            "output": answer,
            "sources": cited_sources(answer, state),
            "tool_calls": [],
            "tool_results": [],
            "status": "ok",
        }
        return {"contributions": [contribution]}

    return synthesizer
