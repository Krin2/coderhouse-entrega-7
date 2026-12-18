"""API + worker sobre fakeredis: encolado, estados, FAILED, HITL y worker perdido."""

import asyncio

import fakeredis
import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.config import load_settings
from app.graph import build_graph
from app.main import create_app
from app.redis_store import JobStore, Status
from app.settings import ServiceSettings
from app.worker import run_job, worker_loop
from tests.test_hitl import ORDER_QUERY, critical_model

SETTINGS = ServiceSettings(job_timeout_seconds=5, lease_seconds=1)


@pytest.fixture(autouse=True)
def no_web_search(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


@pytest.fixture
async def store():
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield JobStore(redis, ttl_seconds=60, lease_seconds=1)
    await redis.aclose()


@pytest.fixture
async def client(store):
    transport = httpx.ASGITransport(app=create_app(store))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


class ExplodingGraph:
    async def ainvoke(self, *args, **kwargs):
        raise RuntimeError("falló el proveedor del LLM")


class SlowGraph:
    async def ainvoke(self, *args, **kwargs):
        await asyncio.sleep(30)


async def submit(client, query="¿Cómo van las ventas de la Aroma X?") -> str:
    response = await client.post("/tasks", json={"query": query})
    assert response.status_code == 202
    return response.json()["job_id"]


async def work_one(store, graph):
    await run_job(await store.dequeue(timeout=1), graph, store, SETTINGS)


async def test_post_returns_job_id_and_enqueues_without_running_anything(client, store):
    job_id = await submit(client)

    job = (await client.get(f"/tasks/{job_id}")).json()

    assert job["status"] == "PENDING"
    assert await store.queue_length() == 1


async def test_ui_page_is_served_and_talks_to_the_api(client):
    response = await client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    for endpoint in ("/tasks", "/approve", "WAITING_APPROVAL"):
        assert endpoint in page
    assert "innerHTML" not in page  # lo que viene de la API se inserta como texto, no como HTML
    assert "/" not in (await client.get("/openapi.json")).json()["paths"]  # la página no ensucia el esquema


async def test_validation_and_unknown_job(client):
    assert (await client.post("/tasks", json={"query": ""})).status_code == 422
    assert (await client.get("/tasks/nope")).status_code == 404
    assert (await client.post("/tasks/nope/approve", json={"approved": True})).status_code == 404


async def test_worker_marks_job_failed_when_the_agent_raises(client, store):
    job_id = await submit(client)

    await work_one(store, ExplodingGraph())

    job = (await client.get(f"/tasks/{job_id}")).json()
    assert job["status"] == "FAILED"
    assert "RuntimeError" in job["error"]
    assert "falló el proveedor" in job["error"]


async def test_worker_marks_job_failed_on_timeout(client, store):
    job_id = await submit(client)
    short = ServiceSettings(job_timeout_seconds=0, lease_seconds=1)

    await run_job(await store.dequeue(timeout=1), SlowGraph(), store, short)

    job = (await client.get(f"/tasks/{job_id}")).json()
    assert job["status"] == "FAILED"
    assert "Tiempo excedido" in job["error"]


async def test_hitl_flow_over_the_api(client, store):
    graph = build_graph(critical_model(), load_settings({}), MemorySaver())
    job_id = await submit(client, ORDER_QUERY)

    await work_one(store, graph)
    job = (await client.get(f"/tasks/{job_id}")).json()
    assert job["status"] == "WAITING_APPROVAL"
    assert job["pending_approval"]["proposal"]["total_cost_usd"] == 6800.0
    assert "result" not in job

    response = await client.post(f"/tasks/{job_id}/approve", json={"approved": True, "comment": "ok"})
    assert response.status_code == 202
    again = await client.post(f"/tasks/{job_id}/approve", json={"approved": True})
    assert again.status_code == 409  # ya no está esperando: no se reanuda dos veces

    await work_one(store, graph)
    job = (await client.get(f"/tasks/{job_id}")).json()
    assert job["status"] == "DONE"
    assert job["order"]["status"] == "EMITIDA"
    assert job["order"]["order_id"] in job["result"]


async def test_rejected_job_is_terminal_and_has_no_order(client, store):
    graph = build_graph(critical_model(), load_settings({}), MemorySaver())
    job_id = await submit(client, ORDER_QUERY)
    await work_one(store, graph)

    await client.post(f"/tasks/{job_id}/approve", json={"approved": False, "comment": "caro"})
    await work_one(store, graph)

    job = (await client.get(f"/tasks/{job_id}")).json()
    assert job["status"] == "REJECTED"
    assert "order" not in job


async def test_cannot_approve_a_job_that_is_not_waiting(client):
    job_id = await submit(client)

    response = await client.post(f"/tasks/{job_id}/approve", json={"approved": True})

    assert response.status_code == 409


async def test_job_left_running_by_a_dead_worker_becomes_failed(client, store):
    job_id = await submit(client)
    await store.dequeue(timeout=1)
    await store.transition(job_id, {Status.PENDING}, Status.RUNNING)  # sin latido
    await asyncio.sleep(1.2)

    job = (await client.get(f"/tasks/{job_id}")).json()

    assert job["status"] == "FAILED"
    assert "dejó de responder" in job["error"]


async def test_worker_loop_runs_five_jobs_concurrently(client, store):
    started: list[int] = []
    peak = 0

    class ConcurrencyProbe:
        async def ainvoke(self, *args, **kwargs):
            nonlocal peak
            started.append(1)
            peak = max(peak, len(started))
            await asyncio.sleep(0.3)
            started.pop()
            return {"final_answer": "ok", "approval": None, "order": None}

    ids = [await submit(client) for _ in range(5)]
    stop = asyncio.Event()
    loop = asyncio.create_task(
        worker_loop(ConcurrencyProbe(), store, ServiceSettings(worker_concurrency=5), stop)
    )
    for _ in range(50):
        statuses = [(await client.get(f"/tasks/{i}")).json()["status"] for i in ids]
        if set(statuses) == {"DONE"}:
            break
        await asyncio.sleep(0.1)
    stop.set()
    await loop

    assert peak == 5
