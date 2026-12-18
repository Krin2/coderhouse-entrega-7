"""API REST: encola tareas del sistema multi-agente y expone su estado.

Ningún endpoint ejecuta el grafo ni llama al LLM: solo hablan con Redis (cliente asíncrono),
así que el event loop nunca se bloquea. El trabajo lo hace `app.worker` en otro proceso.

    POST /tasks                 → 202 {job_id}   (encola)
    GET  /tasks/{id}            → estado, resultado o error
    POST /tasks/{id}/approve    → decisión humana para un job en WAITING_APPROVAL
    GET  /health                → comprueba Redis
    GET  /                      → página para enviar tareas, ver su estado y aprobar (app/static)
"""

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.redis_store import JobStore, Status
from app.settings import load_service_settings


STATIC_DIR = Path(__file__).resolve().parent / "static"


class TaskRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000, description="Solicitud para el sistema multi-agente")


class ApprovalRequest(BaseModel):
    approved: bool
    comment: str = Field(default="", max_length=500)


def create_app(store: JobStore | None = None) -> FastAPI:
    """Crea la app. En las pruebas se inyecta un `JobStore` sobre fakeredis."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        redis = None
        if store is None:
            settings = load_service_settings()
            redis = Redis.from_url(settings.redis_url, decode_responses=True)
            app.state.store = JobStore(redis, settings.job_ttl_seconds, settings.lease_seconds)
        else:
            app.state.store = store
        yield
        if redis is not None:
            await redis.aclose()

    app = FastAPI(title="API de agentes en producción", version="1.0.0", lifespan=lifespan)
    if store is not None:
        app.state.store = store

    @app.exception_handler(RedisError)
    async def redis_unavailable(request: Request, error: RedisError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=503, content={"detail": "Redis no disponible."})

    def jobs(request: Request) -> JobStore:
        return request.app.state.store

    @app.post("/tasks", status_code=202)
    async def create_task(body: TaskRequest, request: Request) -> dict:
        job_id = uuid.uuid4().hex
        await jobs(request).create(job_id, body.query)
        await jobs(request).enqueue(job_id)
        return {"job_id": job_id, "status": Status.PENDING, "status_url": f"/tasks/{job_id}"}

    @app.get("/tasks/{job_id}")
    async def get_task(job_id: str, request: Request) -> dict:
        job = await jobs(request).get(job_id)
        if job is None:
            raise HTTPException(404, "Job no encontrado.")
        return job

    @app.post("/tasks/{job_id}/approve", status_code=202)
    async def approve_task(job_id: str, body: ApprovalRequest, request: Request) -> dict:
        store = jobs(request)
        decision = {"approved": body.approved, "comment": body.comment}
        if await store.get(job_id) is None:
            raise HTTPException(404, "Job no encontrado.")
        moved = await store.transition(
            job_id, {Status.WAITING_APPROVAL}, Status.PENDING, approval=decision
        )
        if not moved:
            current = (await store.get(job_id))["status"]
            raise HTTPException(409, f"El job está en {current}; solo se aprueba en WAITING_APPROVAL.")
        await store.enqueue(job_id, kind="resume", decision=decision)
        return {"job_id": job_id, "status": Status.PENDING, "approved": body.approved}

    @app.get("/", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    async def health(request: Request) -> dict:
        await jobs(request).redis.ping()
        return {"status": "ok", "queue_length": await jobs(request).queue_length()}

    return app


app = create_app()
