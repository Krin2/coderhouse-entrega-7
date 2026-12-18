"""Estado de los jobs y cola de trabajo en Redis (clientes asíncronos).

- `job:{id}`         hash con el estado del job (lo que lee `GET /tasks/{id}`).
- `job:{id}:lease`   latido del worker; si desaparece con el job en RUNNING, el worker murió.
- `queue:tasks`      lista FIFO (LPUSH + BRPOP) con los trabajos pendientes.

Los checkpoints de LangGraph viven en otras claves, gestionadas por `AsyncRedisSaver`.
"""

import json
from datetime import UTC, datetime
from enum import StrEnum

from redis.asyncio import Redis
from redis.exceptions import WatchError

QUEUE_KEY = "queue:tasks"
JSON_FIELDS = ("pending_approval", "approval", "order")


class Status(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    DONE = "DONE"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


TERMINAL = frozenset({Status.DONE, Status.FAILED, Status.REJECTED})


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _encode(fields: dict) -> dict[str, str]:
    return {
        k: json.dumps(v, ensure_ascii=False) if k in JSON_FIELDS else str(v)
        for k, v in fields.items()
        if v is not None
    }


def _decode(raw: dict[str, str]) -> dict:
    job = dict(raw)
    for field in JSON_FIELDS:
        if field in job:
            job[field] = json.loads(job[field])
    return job


class JobStore:
    def __init__(self, redis: Redis, ttl_seconds: int = 86400, lease_seconds: int = 30):
        self.redis = redis
        self.ttl = ttl_seconds
        self.lease_seconds = lease_seconds

    @staticmethod
    def key(job_id: str) -> str:
        return f"job:{job_id}"

    async def create(self, job_id: str, query: str) -> None:
        stamp = now()
        fields = {
            "job_id": job_id,
            "status": Status.PENDING,
            "query": query,
            "created_at": stamp,
            "updated_at": stamp,
        }
        await self.redis.hset(self.key(job_id), mapping=_encode(fields))
        await self.redis.expire(self.key(job_id), self.ttl)

    async def update(self, job_id: str, **fields) -> None:
        """Actualiza campos. `status` acepta un `Status`; un valor None se ignora."""
        fields["updated_at"] = now()
        await self.redis.hset(self.key(job_id), mapping=_encode(fields))
        if fields.get("status") in TERMINAL:
            await self.redis.expire(self.key(job_id), self.ttl)

    async def transition(self, job_id: str, expected: set[Status], new: Status, **fields) -> bool:
        """Cambia de estado solo si el actual es uno de `expected` (atómico con WATCH).

        Evita, por ejemplo, que dos `approve` simultáneos reanuden el mismo job dos veces.
        """
        key = self.key(job_id)
        async with self.redis.pipeline(transaction=True) as pipe:
            try:
                await pipe.watch(key)
                if await pipe.hget(key, "status") not in {s.value for s in expected}:
                    await pipe.unwatch()
                    return False
                pipe.multi()
                pipe.hset(key, mapping=_encode({**fields, "status": new, "updated_at": now()}))
                await pipe.execute()
                return True
            except WatchError:
                return False

    async def get(self, job_id: str) -> dict | None:
        raw = await self.redis.hgetall(self.key(job_id))
        if not raw:
            return None
        job = _decode(raw)
        if await self._lost(job):
            error = "El worker dejó de responder mientras ejecutaba el job."
            if await self.transition(job_id, {Status.RUNNING}, Status.FAILED, error=error):
                job["status"], job["error"] = Status.FAILED.value, error
        return job

    async def _lost(self, job: dict) -> bool:
        """RUNNING sin latido del worker y pasado el período de gracia."""
        if job["status"] != Status.RUNNING:
            return False
        if await self.redis.exists(f"{self.key(job['job_id'])}:lease"):
            return False
        age = (datetime.now(UTC) - datetime.fromisoformat(job["updated_at"])).total_seconds()
        return age > self.lease_seconds

    async def beat(self, job_id: str) -> None:
        await self.redis.set(f"{self.key(job_id)}:lease", "1", ex=self.lease_seconds)

    async def release(self, job_id: str) -> None:
        await self.redis.delete(f"{self.key(job_id)}:lease")

    async def enqueue(self, job_id: str, kind: str = "run", decision: dict | None = None) -> None:
        message = {"job_id": job_id, "kind": kind, "decision": decision}
        await self.redis.lpush(QUEUE_KEY, json.dumps(message, ensure_ascii=False))

    async def dequeue(self, timeout: int = 1) -> dict | None:
        item = await self.redis.brpop([QUEUE_KEY], timeout=timeout)
        return json.loads(item[1]) if item else None

    async def queue_length(self) -> int:
        return await self.redis.llen(QUEUE_KEY)
