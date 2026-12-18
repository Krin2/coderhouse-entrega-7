"""Captura las vistas de Phoenix que sirven de evidencia y las guarda en screenshots/.

Requiere (opcional, no está en requirements.txt): pip install playwright
Usa el Microsoft Edge o Google Chrome instalados, así que no descarga ningún navegador.

Uso: python scripts/capture_screenshots.py [--phoenix http://localhost:6006] [--project entrega-07]
"""

import argparse
from datetime import datetime
from pathlib import Path

import httpx
from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parent.parent / "screenshots"


def project_id(phoenix: str, name: str) -> str:
    query = "{ projects { edges { node { id name } } } }"
    edges = httpx.post(f"{phoenix}/graphql", json={"query": query}).json()["data"]["projects"]["edges"]
    return next(e["node"]["id"] for e in edges if e["node"]["name"] == name)


def slowest_trace(phoenix: str, name: str) -> str:
    spans = httpx.get(f"{phoenix}/v1/projects/{name}/spans", params={"limit": 1000}).json()["data"]
    roots = [s for s in spans if s["parent_id"] is None and s["name"].startswith("job.")]
    def seconds(span: dict) -> float:
        return (datetime.fromisoformat(span["end_time"]) - datetime.fromisoformat(span["start_time"])).total_seconds()

    return max(roots, key=seconds)["context"]["trace_id"]


def open_page(browser, url: str, width: int, height: int, wait_ms: int = 5000) -> Page:
    page = browser.new_page(viewport={"width": width, "height": height})
    page.goto(url)
    page.wait_for_timeout(wait_ms)
    return page


def hitl_trace(phoenix: str, name: str, job_id: str) -> str:
    """Traza de la reanudación (job.resume) del job con aprobación humana."""
    spans = httpx.get(f"{phoenix}/v1/projects/{name}/spans", params={"limit": 1000}).json()["data"]
    roots = [s for s in spans if s["name"] == "job.resume" and s["attributes"].get("job.id") == job_id]
    return roots[0]["context"]["trace_id"]


def main(phoenix: str, name: str, hitl_job: str | None) -> None:
    pid, trace_id = project_id(phoenix, name), slowest_trace(phoenix, name)
    base = f"{phoenix}/projects/{pid}"
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge", headless=True)
        except Exception:
            browser = p.chromium.launch(channel="chrome", headless=True)

        if hitl_job:  # solo la traza de aprobación: no se pisan las capturas de la prueba de carga
            page = open_page(browser, f"{base}/traces/{hitl_trace(phoenix, name, hitl_job)}", 2200, 1250)
            page.screenshot(path=OUT / "07-hitl-reanudacion-aprobada.png")
            browser.close()
            print(f"Captura HITL guardada en {OUT}")
            return

        page = open_page(browser, f"{base}/traces", 3000, 720)
        page.screenshot(path=OUT / "01-trazas-latencia-costo.png")

        page = open_page(browser, f"{base}/traces/{trace_id}", 2200, 1250)
        page.screenshot(path=OUT / "02-traza-detalle-nodos.png")

        page = open_page(browser, f"{base}/sessions", 2200, 800)
        page.screenshot(path=OUT / "03-sesiones-por-job.png")

        page = open_page(browser, f"{base}/metrics", 1800, 1000)
        page.mouse.move(1637, 445)  # punto de latencia: el tooltip muestra P50/P95/P99
        page.wait_for_timeout(800)
        page.screenshot(path=OUT / "04-metricas-latencia-p95.png")
        page.mouse.move(940, 750)  # barra de costo: el tooltip muestra el costo en USD
        page.wait_for_timeout(800)
        page.screenshot(path=OUT / "05-metricas-costo.png")
        page = open_page(browser, f"{base}/spans", 2600, 900)
        box = page.get_by_role("textbox").first
        box.click()
        box.fill("span_kind == 'LLM'")  # llamadas al modelo: muestra el modelo y el costo total
        box.press("Enter")
        page.wait_for_timeout(4000)
        page.screenshot(path=OUT / "06-spans-llm-modelo-costo.png")
        browser.close()
    print(f"Capturas guardadas en {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phoenix", default="http://localhost:6006")
    parser.add_argument("--project", default="entrega-07")
    parser.add_argument("--hitl-job", help="job_id de una tarea con aprobación, para capturar su traza")
    args = parser.parse_args()
    main(args.phoenix, args.project, args.hitl_job)
