import json

import pytest

from app.tools.compute import analizar_sentimiento, calcular, estadisticas
from app.tools.search import buscar_corpus, research_tools, search_corpus


def ids(query: str) -> set[str]:
    return {d["id"] for d in search_corpus(query)}


def test_search_finds_sales_and_all_reviews():
    assert search_corpus("ventas trimestrales cafetera Aroma X")[0]["id"] == "VEN-AROMA"
    assert {f"RES-AROMA-{n}" for n in range(1, 6)} <= ids("reseñas cafetera Aroma X")


def test_search_reports_no_results_and_empty_query():
    assert buscar_corpus.invoke({"consulta": "zzz"}).startswith("SIN_RESULTADOS")
    assert buscar_corpus.invoke({"consulta": "  "}).startswith("ERROR")


def test_web_search_only_with_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert [t.name for t in research_tools()] == ["buscar_corpus"]
    monkeypatch.setenv("TAVILY_API_KEY", "x")
    assert [t.name for t in research_tools()] == ["buscar_corpus", "buscar_web"]


def test_calculator():
    assert calcular.invoke({"expresion": "(486 - 410) / 410 * 100"}).endswith("= 18.5366")


@pytest.mark.parametrize(
    "expression",
    ["1/0", "__import__('os')", "9**999", "2 +", "(-8)**0.5", "1e308*10", "True + 1"],
)
def test_calculator_rejects(expression):
    assert calcular.invoke({"expresion": expression}).startswith("ERROR")


def test_statistics():
    result = json.loads(estadisticas.invoke({"valores": [320, 355, 410, 486]}))
    assert result["total"] == 1571
    assert result["variacion_por_periodo_pct"][-1] == 18.54
    assert result["variacion_total_pct"] == 51.88
    assert estadisticas.invoke({"valores": [1]}).startswith("ERROR")


def test_sentiment_of_corpus_reviews():
    reviews = [d["contenido"] for d in search_corpus("reseña", top_k=20) if d["tipo"] == "resena"]
    assert len(reviews) == 8
    aroma = [
        d["contenido"]
        for d in sorted(search_corpus("reseña Aroma", top_k=20), key=lambda d: d["id"])
        if d["id"].startswith("RES-AROMA")
    ]
    result = json.loads(analizar_sentimiento.invoke({"textos": aroma}))
    assert [r["texto"] for r in result["por_texto"]] == aroma
    assert [r["sentimiento"] for r in result["por_texto"]] == ["positivo", "positivo", "negativo", "positivo", "negativo"]
    assert result["positivos_pct"] == 60.0
    assert analizar_sentimiento.invoke({"textos": []}).startswith("ERROR")
