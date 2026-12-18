"""Lee de Phoenix las métricas de la corrida de carga: latencia p50/p95/p99, costo y tokens por nodo.

Uso: python scripts/phoenix_report.py [--phoenix http://localhost:6006] [--project entrega-07]

Son los mismos datos que muestra el dashboard (los calcula Phoenix a partir de los spans), útiles
para contrastar con las capturas y para ver qué nodo del grafo consume más tokens.
"""

import argparse
import collections
import sys

import httpx

NODES = {"supervisor", "research", "analyst", "synthesizer", "validator", "propose_action"}


def graphql(client: httpx.Client, query: str) -> dict:
    body = client.post("/graphql", json={"query": query}).json()
    if "errors" in body:
        raise SystemExit(f"GraphQL: {body['errors']}")
    return body["data"]


def main(phoenix: str, project: str) -> None:
    with httpx.Client(base_url=phoenix, timeout=30) as client:
        projects = graphql(client, "{ projects { edges { node { id name } } } }")["projects"]["edges"]
        project_id = next(e["node"]["id"] for e in projects if e["node"]["name"] == project)
        stats = graphql(
            client,
            f"""{{ node(id: "{project_id}") {{ ... on Project {{
                traceCount
                p50: latencyMsQuantile(probability: 0.5)
                p95: latencyMsQuantile(probability: 0.95)
                p99: latencyMsQuantile(probability: 0.99)
                costSummary {{ total {{ cost tokens }} prompt {{ cost tokens }} completion {{ cost tokens }} }}
            }} }} }}""",
        )["node"]
        spans = client.get(f"/v1/projects/{project}/spans", params={"limit": 1000}).json()["data"]

    traces = stats["traceCount"]
    cost = stats["costSummary"]
    print(f"Proyecto {project}: {traces} trazas")
    print(f"Latencia  p50 {stats['p50'] / 1000:.1f} s | p95 {stats['p95'] / 1000:.1f} s | p99 {stats['p99'] / 1000:.1f} s")
    print(
        f"Costo     total {cost['total']['cost']:.4f} USD ({cost['total']['tokens']:,.0f} tokens) | "
        f"por ejecución {cost['total']['cost'] / traces:.4f} USD"
    )
    print(
        f"          entrada {cost['prompt']['cost']:.4f} USD ({cost['prompt']['tokens']:,.0f} tok) | "
        f"salida {cost['completion']['cost']:.4f} USD ({cost['completion']['tokens']:,.0f} tok)"
    )

    by_id = {s["context"]["span_id"]: s for s in spans}

    def node_of(span: dict) -> str:
        while span:
            if span["name"] in NODES:
                return span["name"]
            span = by_id.get(span["parent_id"])
        return "(sin nodo)"

    tokens, calls = collections.Counter(), collections.Counter()
    for span in spans:
        if span["span_kind"] == "LLM":
            node = node_of(span)
            tokens[node] += span["attributes"].get("llm.token_count.total") or 0
            calls[node] += 1
    total = sum(tokens.values()) or 1
    print("\nTokens por nodo del grafo:")
    print(f"  {'nodo':<14} {'llamadas':>8} {'tokens':>9} {'%':>6}")
    for node, count in tokens.most_common():
        print(f"  {node:<14} {calls[node]:>8} {count:>9,} {100 * count / total:>5.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phoenix", default="http://localhost:6006")
    parser.add_argument("--project", default="entrega-07")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    main(args.phoenix, args.project)
