"""Configuración de la API y del worker (variables de entorno)."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class ServiceSettings:
    redis_url: str = "redis://localhost:6379/0"
    phoenix_endpoint: str = ""  # vacío = sin observabilidad
    phoenix_project: str = "entrega-07"
    worker_concurrency: int = 5
    job_timeout_seconds: int = 300
    job_ttl_seconds: int = 86400  # los jobs terminados se borran de Redis al cabo de un día
    # Vida de los checkpoints de LangGraph en Redis. También es el plazo máximo para aprobar un
    # job en WAITING_APPROVAL: pasado ese tiempo el checkpoint expira y ya no se puede reanudar.
    checkpoint_ttl_minutes: int = 1440
    lease_seconds: int = 30  # latido del worker: sin él, un job RUNNING se da por perdido


def load_service_settings() -> ServiceSettings:
    load_dotenv()
    env = os.environ
    return ServiceSettings(
        redis_url=env.get("REDIS_URL", ServiceSettings.redis_url),
        phoenix_endpoint=env.get("PHOENIX_COLLECTOR_ENDPOINT", ""),
        phoenix_project=env.get("PHOENIX_PROJECT_NAME", ServiceSettings.phoenix_project),
        worker_concurrency=int(env.get("WORKER_CONCURRENCY", ServiceSettings.worker_concurrency)),
        job_timeout_seconds=int(env.get("JOB_TIMEOUT_SECONDS", ServiceSettings.job_timeout_seconds)),
        job_ttl_seconds=int(env.get("JOB_TTL_SECONDS", ServiceSettings.job_ttl_seconds)),
        checkpoint_ttl_minutes=int(
            env.get("CHECKPOINT_TTL_MINUTES", ServiceSettings.checkpoint_ttl_minutes)
        ),
        lease_seconds=int(env.get("LEASE_SECONDS", ServiceSettings.lease_seconds)),
    )
