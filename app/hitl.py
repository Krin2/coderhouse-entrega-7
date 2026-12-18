"""Human-in-the-loop: una orden de reposición es una acción crítica y exige aprobación humana.

Flujo: `validator` (respuesta aprobada) → `propose_action` → `approval` → `execute_action`.

- `propose_action` solo corre si el usuario pidió *ejecutar* una orden (no una recomendación).
  El modelo propone producto y cantidad; el costo se calcula en código con el corpus.
- `approval` llama a `interrupt()`: el grafo se detiene, el checkpoint queda en Redis y el
  worker marca el job como WAITING_APPROVAL. Se reanuda con `Command(resume={...})`, que
  llega por `POST /tasks/{id}/approve`.
- `execute_action` es el único nodo con efecto secundario y está separado de `approval`
  a propósito: al reanudar, LangGraph vuelve a ejecutar el nodo interrumpido desde el
  principio, y el efecto no debe repetirse.
"""

import re
import uuid

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.agents.base import user_query
from app.state import OrchestratorState
from app.tools.search import search_corpus

MAX_ORDER_UNITS = 5000

ACTION_REQUEST = re.compile(
    r"\b(?:gener|cre|emit|ejecut|realiz|registr|lanz|solicit|hag|hac|haz|pid|ped)\w*\b"
    r"[^.?!]{0,40}\b(?:orden|pedido)\b"
    r"|\b(?:repón|repone|ordena|ordená|compra)\b",
    re.IGNORECASE,
)
UNIT_COST = re.compile(r"costo de compra:\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE)
LEAD_DAYS = re.compile(r"plazo de reposici\w+ del proveedor:\s*(\d+)", re.IGNORECASE)

PROMPT = """Preparas una orden de reposición de stock para una tienda.
Usa la solicitud del usuario y el análisis para elegir el producto exacto (tal como figura
en la base: por ejemplo "Cafetera Aroma X") y la cantidad de unidades a pedir.
Si la solicitud indica una cantidad, úsala; si no, propón una cantidad razonable según el análisis.
Explica en una frase el motivo."""


class OrderProposal(BaseModel):
    """Orden de reposición propuesta."""

    product: str = Field(description="Nombre exacto del producto")
    quantity: int = Field(description="Unidades a pedir al proveedor")
    rationale: str = Field(description="Motivo, en una frase")


def requests_action(query: str) -> bool:
    """¿El usuario pide ejecutar una orden (y no solo una recomendación)?"""
    return bool(ACTION_REQUEST.search(query))


def stock_record(product: str) -> dict | None:
    """Documento de stock del corpus para ese producto, o None si no existe."""
    wanted = product.strip().lower()
    for doc in search_corpus(f"stock {product}", top_k=20):
        if doc["tipo"] == "stock" and doc["producto"].lower() == wanted:
            return doc
    return None


def build_proposal(product: str, quantity: int, rationale: str) -> dict | None:
    """Propuesta validada en código: producto real, cantidad acotada y costo calculado."""
    record = stock_record(product)
    if record is None or not 1 <= quantity <= MAX_ORDER_UNITS:
        return None
    cost, lead = UNIT_COST.search(record["contenido"]), LEAD_DAYS.search(record["contenido"])
    if cost is None:
        return None
    unit_cost = float(cost.group(1).replace(",", "."))
    total = round(unit_cost * quantity, 2)
    return {
        "action": "crear_orden_reposicion",
        "product": record["producto"],
        "quantity": quantity,
        "unit_cost_usd": unit_cost,
        "total_cost_usd": total,
        "supplier_lead_days": int(lead.group(1)) if lead else None,
        "rationale": rationale,
        "source": record["id"],
        "critical_reason": f"Compra al proveedor por {total:,.2f} USD: efecto secundario con costo.",
    }


def make_propose_node(model: BaseChatModel):
    proposer = model.with_structured_output(OrderProposal)

    def propose_action(state: OrchestratorState) -> dict:
        analysis = [c["output"] for c in state["contributions"] if c["agent"] == "analyst"]
        context = (
            f"Solicitud del usuario: {user_query(state)}\n\n"
            f"Análisis:\n{analysis[-1] if analysis else '(sin análisis)'}\n\n"
            f"Respuesta entregada:\n{state['final_answer']}"
        )
        draft = proposer.invoke([SystemMessage(PROMPT), HumanMessage(context)])
        proposal = build_proposal(draft.product, draft.quantity, draft.rationale)
        if proposal is None:
            note = (
                "\n\nNo se generó la orden de reposición: no se pudo identificar un producto "
                "y una cantidad válidos."
            )
            return {"proposal": None, "final_answer": state["final_answer"] + note}
        return {"proposal": proposal}

    return propose_action


def approval(state: OrchestratorState) -> dict:
    """Pausa obligatoria: no sigue hasta recibir la decisión humana."""
    decision = interrupt(
        {
            "type": "approval_required",
            "reason": state["proposal"]["critical_reason"],
            "proposal": state["proposal"],
            "question": "¿Aprobás ejecutar esta orden de reposición?",
        }
    )
    if not isinstance(decision, dict):
        decision = {"approved": False, "comment": "Respuesta de aprobación inválida."}
    return {
        "approval": {
            "approved": decision.get("approved") is True,
            "comment": str(decision.get("comment", "")),
        }
    }


def execute_action(state: OrchestratorState) -> dict:
    """Efecto secundario (simulado): emite la orden. Solo emite si hubo aprobación."""
    comment = state["approval"]["comment"]
    if not state["approval"]["approved"]:
        note = "\n\nOrden de reposición rechazada por el aprobador; no se ejecutó ninguna acción."
        if comment:
            note += f" Motivo: {comment}"
        return {"final_answer": state["final_answer"] + note, "messages": [AIMessage(note.strip())]}
    proposal = state["proposal"]
    order = {**proposal, "order_id": f"OC-{uuid.uuid4().hex[:8].upper()}", "status": "EMITIDA"}
    note = (
        f"\n\nOrden {order['order_id']} emitida: {order['quantity']} unidades de "
        f"{order['product']} por {order['total_cost_usd']:,.2f} USD (aprobada)."
    )
    return {
        "order": order,
        "final_answer": state["final_answer"] + note,
        "messages": [AIMessage(note.strip())],
    }


def route_after_validator(state: OrchestratorState) -> str:
    """Respuesta lista: fin, o acción crítica si el usuario pidió ejecutar una orden."""
    if not state["task_completed"]:
        return "supervisor"
    return "propose_action" if requests_action(user_query(state)) else "__end__"


def route_after_proposal(state: OrchestratorState) -> str:
    return "approval" if state["proposal"] else "__end__"
