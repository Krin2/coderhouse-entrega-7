"""Guiones del modelo falso para recorrer el grafo completo sin costo.

Cada guion es la lista de respuestas del modelo en el orden en que el grafo las pide.
El grafo, las guardas, las herramientas y la validación son los reales.
"""

from langchain_core.messages import AIMessage

from tests.fakes import ScriptedModel, call, report, scripted

QUERY = "¿Cuánto crecieron las ventas de la cafetera Aroma X y conviene ampliar el stock?"


INSTRUCTIONS = {
    "research": "Busca las ventas trimestrales de la cafetera Aroma X y cita las fuentes.",
    "analyst": "Calcula el crecimiento de las ventas con los datos encontrados.",
    "synthesize": "Redacta la respuesta final con las fuentes.",
}
REVIEWS = {
    "research": "Todavía faltan datos.",
    "analyst": "La investigación está respaldada; falta el análisis.",
    "synthesize": "Se considera suficiente para responder.",
}


def decide(next_agent: str, review: str = "", instruction: str = "") -> AIMessage:
    return call(
        "Decision",
        review=review or REVIEWS[next_agent],
        next_agent=next_agent,
        instruction=instruction or INSTRUCTIONS[next_agent],
    )


def research() -> list[AIMessage]:
    return [
        call("buscar_corpus", consulta="ventas cafetera Aroma X"),
        report("Ventas oficiales: 410 y 486 unidades en los dos últimos trimestres.", ["VEN-AROMA"]),
    ]


def analysis(expression: str, summary: str, missing: str = "") -> list[AIMessage]:
    return [call("calcular", expresion=expression), report(summary, ["VEN-AROMA"], missing)]


def happy_path() -> ScriptedModel:
    return scripted(
        decide("research"),
        *research(),
        decide("analyst", "Hay datos de ventas."),
        *analysis("486 - 410", "Se vendieron 76 unidades más."),
        decide("synthesize", "Análisis respaldado."),
        AIMessage("Las ventas subieron 76 unidades [VEN-AROMA]."),
    )


def rejected_then_fixed() -> ScriptedModel:
    """El borrador incluye un porcentaje que nadie calculó."""
    return scripted(
        decide("research"),
        *research(),
        decide("analyst"),
        *analysis("486 - 410", "Se vendieron 76 unidades más."),
        decide("synthesize"),
        AIMessage("Las ventas subieron 18,54 % [VEN-AROMA]."),
        decide("analyst", "Falta calcular el porcentaje.", "Calcula el crecimiento porcentual."),
        *analysis("(486 - 410) / 410 * 100", "Crecimiento de 18,54 %."),
        decide("synthesize", "El porcentaje ya está calculado."),
        AIMessage("Las ventas subieron 18,54 % [VEN-AROMA]."),
    )


def analyst_never_satisfied() -> ScriptedModel:
    """El Analista siempre declara un dato faltante y el Supervisor quiere cerrar igual."""
    incomplete = analysis("486 - 410", "76 unidades más.", missing="demanda proyectada")
    return scripted(
        decide("research"),
        *research(),
        decide("analyst"),
        *incomplete,
        decide("synthesize"),  # la guarda lo devuelve a research
        *research(),
        decide("synthesize"),  # la guarda exige rehacer el análisis
        *incomplete,
        decide("synthesize"),
        *research(),
        decide("synthesize"),
        *incomplete,
        decide("synthesize"),  # sin revisiones disponibles: se cierra con advertencia
        AIMessage("Se vendieron 76 unidades más [VEN-AROMA]; falta la demanda proyectada."),
    )


def draft_never_valid() -> ScriptedModel:
    """El Sintetizador insiste con una cifra inventada."""
    bad = AIMessage("Se venderán 999 unidades [VEN-AROMA].")
    return scripted(
        decide("research"),
        *research(),
        decide("analyst"),
        *analysis("486 - 410", "76 unidades más."),
        decide("synthesize"),
        bad,
        decide("synthesize"),
        bad,
        decide("synthesize"),
        bad,
    )
