"""Prueba de carga: N peticiones concurrentes contra la API.

Uso: python scripts/load_test.py [--url http://localhost:8000] [--n 5] [--output screenshots/load_test.json]

Lanza las N peticiones a la vez (asyncio.gather), espera a que cada job termine y muestra la
latencia de extremo a extremo medida por el cliente (encolado + ejecución). El costo por
ejecución y la latencia p95 "oficiales" son los que calcula Phoenix; esta tabla sirve para
contrastarlos y para ubicar cada job (session.id en Phoenix = job_id).
"""

import argparse
import asyncio
import json
import math
import sys
import time

import httpx

QUERIES = [
    "Investiga las ventas trimestrales y las reseñas de la cafetera Aroma X. Calcula el "
    "crecimiento y el sentimiento de las reseñas, y dime si conviene ampliar el stock.",
    "Analiza las ventas del molinillo Grano M, calcula su variación entre los dos últimos "
    "trimestres y dime si conviene ampliar el stock.",
    "¿Cómo son las reseñas de la cafetera Aroma X? Calcula el porcentaje de reseñas positivas.",
    "¿Cuánto vendió el molinillo Grano M en el último trimestre y qué sentimiento tienen sus reseñas?",
    "Compara el stock actual de la cafetera Aroma X con la demanda esperada durante el plazo de "
    "reposición del proveedor y dime si alcanza.",
]
TERMINAL = {"DONE", "FAILED", "REJECTED"}


def percentile(values: list[float], q: float) -> float:
    """Percentil por interpolación lineal (el mismo método que numpy por defecto)."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


async def run_one(client: httpx.AsyncClient, index: int, query: str, timeout: float) -> dict:
    started = time.perf_counter()
    response = await client.post("/tasks", json={"query": query})
    response.raise_for_status()
    job_id = response.json()["job_id"]
    accepted_ms = (time.perf_counter() - started) * 1000
    status = "PENDING"
    while time.perf_counter() - started < timeout:
        job = (await client.get(f"/tasks/{job_id}")).json()
        status = job["status"]
        if status in TERMINAL or status == "WAITING_APPROVAL":
            break
        await asyncio.sleep(1)
    return {
        "request": index,
        "job_id": job_id,
        "status": status,
        "accepted_ms": round(accepted_ms),
        "total_s": round(time.perf_counter() - started, 2),
        "error": job.get("error"),
    }


async def main(url: str, n: int, timeout: float, output: str | None) -> int:
    queries = [QUERIES[i % len(QUERIES)] for i in range(n)]
    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        wall = time.perf_counter()
        results = await asyncio.gather(*(run_one(client, i + 1, q, timeout) for i, q in enumerate(queries)))
        wall = time.perf_counter() - wall

    print(f"{'#':>2}  {'job_id':<32}  {'estado':<10}  {'POST (ms)':>9}  {'total (s)':>9}")
    for r in results:
        print(f"{r['request']:>2}  {r['job_id']:<32}  {r['status']:<10}  {r['accepted_ms']:>9}  {r['total_s']:>9}")
    totals = [r["total_s"] for r in results]
    summary = {
        "requests": n,
        "wall_clock_s": round(wall, 2),
        "p50_s": round(percentile(totals, 0.50), 2),
        "p95_s": round(percentile(totals, 0.95), 2),
        "max_post_ms": max(r["accepted_ms"] for r in results),
        "done": sum(r["status"] == "DONE" for r in results),
    }
    print(f"\n{n} peticiones concurrentes en {summary['wall_clock_s']} s | "
          f"p50 {summary['p50_s']} s | p95 {summary['p95_s']} s | "
          f"POST más lento {summary['max_post_ms']} ms | DONE {summary['done']}/{n}")
    if output:
        with open(output, "w", encoding="utf-8") as file:
            json.dump({"summary": summary, "jobs": results}, file, indent=2, ensure_ascii=False)
        print(f"Resultados guardados en {output}")
    return 0 if summary["done"] == n else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("-n", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(args.url, args.n, args.timeout, args.output)))
