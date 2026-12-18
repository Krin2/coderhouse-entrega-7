"""Herramientas del Analista: aritmética, estadísticas y sentimiento, sin LLM.

Los errores se devuelven como texto `ERROR: ...` para que el agente pueda corregirse.
"""

import ast
import json
import math
import operator
import statistics

from langchain_core.tools import tool

from app.tools.text import tokenize

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

POSITIVE = frozenset(
    "excelente delicioso facil encanta rapida rapido silenciosa silencioso recomiendo "
    "buena bueno bien conforme compacto genial perfecto".split()
)
NEGATIVE = frozenset(
    "rota roto rompio lento lenta mala malo pesimo decepcionante gotea ruido "
    "calienta defectuoso caro".split()
)
NEGATIONS = frozenset("no nunca tampoco sin".split())


def _evaluate(node: ast.AST) -> float:
    """Recorre el árbol admitiendo solo números y operadores aritméticos (nada de `eval`)."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("potencia demasiado grande")
        return OPERATORS[type(node.op)](left, right)
    raise ValueError("solo se admiten números y + - * / % **")


@tool
def calcular(expresion: str) -> str:
    """Evalúa una expresión aritmética, por ejemplo "(486 - 410) / 410 * 100"."""
    try:
        if len(expresion) > 200:
            raise ValueError("expresión demasiado larga")
        value = _evaluate(ast.parse(expresion, mode="eval").body)
        if isinstance(value, complex) or not math.isfinite(value):
            raise ValueError("el resultado no es un número real finito")
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as error:
        return f"ERROR: no se pudo calcular '{expresion[:80]}': {error}"
    return f"{expresion} = {round(value, 4)}"


def _change(before: float, after: float) -> float | None:
    """Variación porcentual; `None` si se parte de cero."""
    return round((after - before) / abs(before) * 100, 2) if before else None


@tool
def estadisticas(valores: list[float]) -> str:
    """Resume una serie numérica ordenada del período más antiguo al más reciente.

    Devuelve total, promedio, mediana, mínimo, máximo y variaciones porcentuales.
    """
    if len(valores) < 2:
        return "ERROR: se necesitan al menos 2 valores."
    return json.dumps(
        {
            "total": round(sum(valores), 4),
            "promedio": round(statistics.fmean(valores), 2),
            "mediana": statistics.median(valores),
            "minimo": min(valores),
            "maximo": max(valores),
            "variacion_por_periodo_pct": [_change(a, b) for a, b in zip(valores, valores[1:])],
            "variacion_total_pct": _change(valores[0], valores[-1]),
        }
    )


def score_text(text: str) -> int:
    """Palabras positivas menos negativas; "no", "sin", etc. invierten la siguiente."""
    score, negated = 0, 0
    for token in tokenize(text):
        if token in NEGATIONS:
            negated = 3  # alcance de la negación, en palabras
            continue
        value = (token in POSITIVE) - (token in NEGATIVE)
        if value:
            score += -value if negated else value
            negated = 0
        else:
            negated = max(negated - 1, 0)
    return score


def label(score: int) -> str:
    return "positivo" if score > 0 else "negativo" if score < 0 else "neutro"


@tool
def analizar_sentimiento(textos: list[str]) -> str:
    """Clasifica cada reseña como positiva, negativa o neutra y resume el conjunto.

    Pasa el texto completo de cada reseña, una por elemento de la lista.
    """
    if not textos:
        return "ERROR: la lista de textos está vacía."
    labels = [label(score_text(t)) for t in textos]
    counts = {name: labels.count(name) for name in ("positivo", "negativo", "neutro")}
    return json.dumps(
        {
            "por_texto": [
                {"texto": text, "sentimiento": name} for text, name in zip(textos, labels)
            ],
            "conteo": counts,
            "positivos_pct": round(counts["positivo"] / len(textos) * 100, 2),
        },
        ensure_ascii=False,
    )


ANALYST_TOOLS = [calcular, estadisticas, analizar_sentimiento]
