"""Observabilidad con Arize Phoenix a través de OpenInference.

`init_observability()` registra el exportador OTLP hacia Phoenix e instrumenta LangChain/LangGraph
automáticamente: cada nodo del grafo, cada llamada al LLM (con tokens de entrada y salida, que
Phoenix usa para calcular el costo) y cada herramienta quedan como spans.

`trace_job()` abre un span raíz por job y marca todas sus trazas con `session.id = job_id`,
así en Phoenix se filtra por job y el p95 se lee sobre trazas completas, no sobre llamadas sueltas.
Si no hay endpoint configurado, todo es un no-op y la API funciona igual.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

logger = logging.getLogger(__name__)

_tracer: trace.Tracer | None = None


def init_observability(endpoint: str, project_name: str) -> bool:
    """Devuelve True si quedó activa. Es seguro llamarla más de una vez."""
    global _tracer
    if not endpoint:
        logger.warning("PHOENIX_COLLECTOR_ENDPOINT vacío: observabilidad desactivada.")
        return False
    if _tracer is not None:
        return True
    from phoenix.otel import register

    provider = register(
        project_name=project_name,
        endpoint=endpoint.rstrip("/") + "/v1/traces",
        auto_instrument=True,  # detecta openinference-instrumentation-langchain
        batch=True,
        verbose=False,
    )
    _tracer = provider.get_tracer("entrega-07")
    return True


class _NoSpan:
    """Span nulo para cuando la observabilidad está desactivada."""

    def set_attribute(self, *args, **kwargs) -> None:
        pass

    def set_status(self, *args, **kwargs) -> None:
        pass


def record_output(span, text: str) -> None:
    """Deja la salida del job en el span raíz y lo marca como OK."""
    span.set_attribute("output.value", text)
    span.set_status(Status(StatusCode.OK))


@contextmanager
def trace_job(job_id: str, query: str, kind: str = "run") -> Iterator[trace.Span | _NoSpan]:
    """Span raíz del job + `session.id`. Registra la excepción si el job falla."""
    if _tracer is None:
        yield _NoSpan()
        return
    from openinference.instrumentation import using_session

    with using_session(job_id), _tracer.start_as_current_span(
        f"job.{kind}",
        attributes={
            "openinference.span.kind": "CHAIN",
            "input.value": query,
            "job.id": job_id,
        },
    ) as span:
        try:
            yield span
        except BaseException as error:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            raise


def flush() -> None:
    """Envía los spans pendientes (al cerrar el worker)."""
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()
