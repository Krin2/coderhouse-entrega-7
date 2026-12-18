"""Worker: proceso separado que toma jobs de la cola de Redis y ejecuta el grafo.

Estados: PENDING → RUNNING → DONE | FAILED | REJECTED, con RUNNING → WAITING_APPROVAL → PENDING
(aprobación) → RUNNING cuando el grafo se pausa en el nodo HITL.

Cualquier excepción durante la ejecución deja el job en FAILED con el error guardado en Redis:
el cliente que hace polling siempre llega a un estado terminal o a WAITING_APPROVAL.

Uso: python -m app.worker
"""

import asyncio
import contextlib
import logging

from langgraph.types import Command
from redis.asyncio import Redis

from app.observability import flush, init_observability, record_output, trace_job
from app.redis_store import JobStore, Status
from app.settings import ServiceSettings, load_service_settings
from app.state import initial_state

logger = logging.getLogger("worker")


async def _heartbeat(store: JobStore, job_id: str) -> None:
    while True:
        await store.beat(job_id)
        await asyncio.sleep(store.lease_seconds / 3)


def _error_text(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"[:1000]


async def run_job(
    message: dict, graph, store: JobStore, settings: ServiceSettings
) -> None:
    """Ejecuta (o reanuda) un job y deja su resultado o su error en Redis."""
    job_id, kind = message["job_id"], message.get("kind", "run")
    job = await store.get(job_id)
    if job is None:
        logger.warning("Job %s no existe; se descarta.", job_id)
        return
    if not await store.transition(job_id, {Status.PENDING}, Status.RUNNING):
        logger.warning("Job %s no está PENDING (%s); se descarta.", job_id, job["status"])
        return

    heartbeat = asyncio.create_task(_heartbeat(store, job_id))
    try:
        graph_input = (
            Command(resume=message["decision"]) if kind == "resume" else initial_state(job["query"])
        )
        config = {"configurable": {"thread_id": job_id}}
        with trace_job(job_id, job["query"], kind) as span:
            result = await asyncio.wait_for(
                graph.ainvoke(graph_input, config), timeout=settings.job_timeout_seconds
            )
            interrupts = result.get("__interrupt__")
            record_output(
                span,
                "ESPERANDO APROBACIÓN HUMANA" if interrupts else result.get("final_answer", ""),
            )
        if interrupts:
            await store.update(
                job_id, status=Status.WAITING_APPROVAL, pending_approval=interrupts[0].value
            )
            return
        approval = result.get("approval")
        rejected = bool(approval) and not approval["approved"]
        await store.update(
            job_id,
            status=Status.REJECTED if rejected else Status.DONE,
            result=result["final_answer"],
            approval=approval,
            order=result.get("order"),
        )
    except asyncio.CancelledError:
        await store.update(job_id, status=Status.FAILED, error="Worker detenido durante la ejecución.")
        raise
    except TimeoutError:
        await store.update(
            job_id, status=Status.FAILED, error=f"Tiempo excedido ({settings.job_timeout_seconds} s)."
        )
    except Exception as error:  # noqa: BLE001 - el job nunca debe quedar en RUNNING
        logger.exception("Job %s falló", job_id)
        await store.update(job_id, status=Status.FAILED, error=_error_text(error))
    finally:
        heartbeat.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat
        await store.release(job_id)


async def worker_loop(
    graph, store: JobStore, settings: ServiceSettings, stop: asyncio.Event | None = None
) -> None:
    """Toma jobs de la cola, hasta `settings.worker_concurrency` a la vez."""
    stop = stop or asyncio.Event()
    slots = asyncio.Semaphore(settings.worker_concurrency)
    running: set[asyncio.Task] = set()

    def finished(task: asyncio.Task) -> None:
        running.discard(task)
        slots.release()

    while not stop.is_set():
        await slots.acquire()
        message = await store.dequeue(timeout=1)
        if message is None:
            slots.release()
            continue
        task = asyncio.create_task(run_job(message, graph, store, settings))
        running.add(task)
        task.add_done_callback(finished)
    await asyncio.gather(*running, return_exceptions=True)


async def main() -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    from app.graph import build_graph

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    settings = load_service_settings()
    active = init_observability(settings.phoenix_endpoint, settings.phoenix_project)
    logger.info("Observabilidad Phoenix: %s", "activa" if active else "desactivada")

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    store = JobStore(redis, settings.job_ttl_seconds, settings.lease_seconds)
    ttl = {"default_ttl": settings.checkpoint_ttl_minutes, "refresh_on_read": True}
    async with AsyncRedisSaver.from_conn_string(settings.redis_url, ttl=ttl) as saver:
        await saver.asetup()
        graph = build_graph(checkpointer=saver)
        logger.info("Worker listo (concurrencia %d).", settings.worker_concurrency)
        try:
            await worker_loop(graph, store, settings)
        finally:
            flush()
            await redis.aclose()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())
