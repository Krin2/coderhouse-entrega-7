"""Herramientas del Investigador: corpus local (BM25) y, si hay clave, Tavily."""

import json
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from app.tools.text import tokenize

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.json"
STOPWORDS = frozenset(
    "a al con de del el en es la las lo los o para por que se sobre su un una y".split()
)


def _terms(text: str) -> list[str]:
    """Tokens sin palabras vacías y con los plurales recortados."""
    return [
        t[:-1] if len(t) > 3 and t.endswith("s") else t
        for t in tokenize(text)
        if t not in STOPWORDS
    ]


@lru_cache
def _index() -> tuple[list[dict], list[Counter]]:
    docs = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    counts = [
        Counter(_terms(f"{d['tipo']} {d['producto']} {d['titulo']} {d['contenido']}"))
        for d in docs
    ]
    return docs, counts


def search_corpus(query: str, top_k: int = 8) -> list[dict]:
    """Documentos más relevantes según BM25; lista vacía si nada coincide."""
    docs, counts = _index()
    average = sum(c.total() for c in counts) / len(counts)
    scores = [0.0] * len(docs)
    for term in set(_terms(query)):
        matches = sum(term in c for c in counts)
        if not matches:
            continue
        idf = math.log(1 + (len(docs) - matches + 0.5) / (matches + 0.5))
        for i, c in enumerate(counts):
            norm = 1.5 * (0.25 + 0.75 * c.total() / average)
            scores[i] += idf * c[term] * 2.5 / (c[term] + norm)
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked[:top_k] if scores[i] > 0]


@tool
def buscar_corpus(consulta: str) -> str:
    """Busca en la base interna de la tienda: ventas, stock, reseñas, notas y políticas.

    Usa una consulta por tema y nombra el producto, por ejemplo "reseñas cafetera Aroma X".
    Devuelve JSON con los documentos encontrados; cita sus `id` como fuentes.
    """
    if not consulta.strip():
        return "ERROR: la consulta está vacía."
    results = search_corpus(consulta)
    if not results:
        return "SIN_RESULTADOS: ningún documento coincide con la consulta."
    return json.dumps(results, ensure_ascii=False)


@tool
def buscar_web(consulta: str) -> str:
    """Busca en internet información externa que no esté en la base interna."""
    from langchain_tavily import TavilySearch

    try:
        response = TavilySearch(max_results=4).invoke({"query": consulta})
        results = [
            {"id": r["url"], "titulo": r["title"], "contenido": r["content"]}
            for r in response["results"]
        ]
    except Exception as error:  # red, cuota o clave: el agente debe poder seguir
        return f"ERROR: la búsqueda web falló ({type(error).__name__})."
    return json.dumps(results, ensure_ascii=False) if results else "SIN_RESULTADOS"


def research_tools() -> list[BaseTool]:
    """Tavily se ofrece solo si hay `TAVILY_API_KEY`."""
    return [buscar_corpus, buscar_web] if os.environ.get("TAVILY_API_KEY") else [buscar_corpus]
