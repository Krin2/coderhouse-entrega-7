# API de producción y monitoreo activo

API REST (FastAPI) que expone el orquestador multi-agente del módulo 6 (Supervisor + Investigador + Analista + Sintetizador + validación en código) como un servicio de producción:

- **Asíncrona**: `POST /tasks` encola y devuelve un `job_id` al instante; un **worker** en otro proceso ejecuta el grafo.
- **Estado en Redis**: estado de cada job (`PENDING → RUNNING → DONE | FAILED | REJECTED`) y **checkpoints de LangGraph** (`AsyncRedisSaver`).
- **Observabilidad**: trazas de cada nodo, llamada al LLM y herramienta en **Arize Phoenix** (OpenInference), con costo y latencia.
- **Human-in-the-loop**: una orden de reposición (acción con costo y efecto secundario) pausa el grafo hasta que una persona la aprueba por la API.

```
cliente ──POST /tasks──▶ API (FastAPI) ──LPUSH──▶ Redis ◀──BRPOP── Worker ──ainvoke──▶ Grafo LangGraph
   ▲                          │                    │ job:{id} (estado)     │             │ checkpoints en Redis
   └──GET /tasks/{id}─────────┘                    └───────────────────────┘             └─▶ trazas OTLP ─▶ Phoenix
```

## Estructura

```
app/
  main.py           FastAPI: POST /tasks, GET /tasks/{id}, POST /tasks/{id}/approve, GET /health, GET / (UI)
  static/index.html página para enviar tareas, ver su estado y aprobar (HTML + JS, sin dependencias)
  worker.py         consume la cola, ejecuta el grafo y actualiza el estado (incluye FAILED y timeout)
  graph.py          orquestador del M6 + nodos de acción crítica; recibe el checkpointer
  hitl.py           propose_action → approval (interrupt) → execute_action
  redis_store.py    estado de jobs y cola sobre Redis (cliente asíncrono)
  observability.py  Phoenix/OpenInference: instrumentación y span raíz por job
  settings.py       variables de entorno del servicio
  agents/ tools/ data/ state.py config.py     sistema multi-agente del módulo 6
scripts/            load_test.py · phoenix_report.py · capture_screenshots.py
tests/              58 pruebas (modelo guionado + fakeredis, sin costo ni red)
screenshots/        evidencia del dashboard de Phoenix
docker-compose.yml  redis-stack + phoenix + api + worker
```

## Grafo

Los nodos `propose_action`, `approval` y `execute_action` son nuevos respecto al módulo 6; el resto no cambió. Una prueba falla si este diagrama deja de coincidir con el grafo compilado.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	research(research)
	analyst(analyst)
	synthesizer(synthesizer)
	validator(validator)
	propose_action(propose_action)
	approval(approval)
	execute_action(execute_action)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	analyst --> supervisor;
	approval --> execute_action;
	propose_action -.-> __end__;
	propose_action -.-> approval;
	research --> supervisor;
	supervisor -.-> analyst;
	supervisor -.-> research;
	supervisor -. &nbsp;synthesize&nbsp; .-> synthesizer;
	synthesizer --> validator;
	validator -.-> __end__;
	validator -.-> propose_action;
	validator -.-> supervisor;
	execute_action --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Nodo nuevo | Qué hace |
|---|---|
| `propose_action` | Solo corre si el usuario pidió **ejecutar** una orden (no una recomendación). El modelo propone producto y cantidad; el producto, la cantidad y el **costo se validan y calculan en código** con el corpus. |
| `approval` | `interrupt()`: **pausa obligatoria**. El checkpoint queda en Redis y el job pasa a `WAITING_APPROVAL`. Se reanuda con `Command(resume=...)`. |
| `execute_action` | Único nodo con efecto secundario (emite la orden, simulada). Está separado de `approval` porque LangGraph repite el nodo interrumpido al reanudar y el efecto no debe duplicarse. Sin aprobación, no emite nada. |

## Cómo levantarlo

Requisitos: Python 3.12+, Docker y una `OPENAI_API_KEY`.

```powershell
git clone git@github.com:Krin2/coderhouse-entrega-7.git; cd coderhouse-entrega-7
copy .env.example .env        # completar OPENAI_API_KEY
```

### Opción A: todo con Docker Compose

```powershell
docker compose up --build -d
```

Levanta Redis Stack (6379), Phoenix (http://localhost:6006), la API (http://localhost:8000, docs en `/docs`) y el worker. Phoenix tarda unos 30 s en estar listo la primera vez.

### Opción B: Redis y Phoenix en Docker, API y worker locales

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
docker compose up -d redis phoenix

# en dos terminales:
.\.venv\Scripts\python -m app.worker
.\.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

> Redis debe ser **Redis Stack** (RediSearch + RedisJSON): el checkpointer de LangGraph lo exige. Un Redis común no sirve. El compose usa `redis/redis-stack-server`.

## Probar la API

### Desde el navegador

Con la API levantada, abrí **http://localhost:8000/**: una página para enviar tareas, seguir su estado (se actualiza sola cada 2 s) y **aprobar o rechazar** las órdenes de reposición, mostrando la propuesta con su costo. Trae dos consultas de ejemplo: una recomendación y otra que dispara la aprobación humana. Los jobs enviados se recuerdan al recargar la página. También están Swagger (`/docs`) y un enlace a las trazas en Phoenix.

![Página: job esperando aprobación](screenshots/08-ui-aprobacion-pendiente.png)

### Desde la línea de comandos

```powershell
# 1. Encolar: responde 202 con el job_id, sin esperar al agente
$r = Invoke-RestMethod -Method Post http://localhost:8000/tasks -ContentType 'application/json' `
     -Body '{"query": "¿Conviene ampliar el stock de la cafetera Aroma X?"}'
# 2. Consultar el estado (PENDING / RUNNING / WAITING_APPROVAL / DONE / FAILED / REJECTED)
Invoke-RestMethod "http://localhost:8000/tasks/$($r.job_id)"
```

### Flujo con aprobación humana

Pedir que se **ejecute** una orden dispara la pausa:

```powershell
$r = Invoke-RestMethod -Method Post http://localhost:8000/tasks -ContentType 'application/json; charset=utf-8' `
     -Body '{"query": "Analiza las ventas de la cafetera Aroma X y genera una orden de reposición de 100 unidades si conviene ampliar el stock."}'
Invoke-RestMethod "http://localhost:8000/tasks/$($r.job_id)"      # status: WAITING_APPROVAL + pending_approval con la orden y su costo

# Aprobar (o "approved": false para rechazar; el job termina en REJECTED y no se emite nada)
Invoke-RestMethod -Method Post "http://localhost:8000/tasks/$($r.job_id)/approve" -ContentType 'application/json' `
     -Body '{"approved": true, "comment": "OK compras"}'
Invoke-RestMethod "http://localhost:8000/tasks/$($r.job_id)"      # status: DONE + order {order_id, status: EMITIDA}
```

Aprobar un job que no está en `WAITING_APPROVAL` responde `409`, así que una decisión no se aplica dos veces.

### Manejo de errores

Cualquier excepción del agente (clave inválida, cuota, error de herramienta, timeout de `JOB_TIMEOUT_SECONDS`) deja el job en **`FAILED`** con el error en el campo `error`; el polling siempre termina. Si el worker muere a mitad de un job, el latido (`job:{id}:lease`) expira y `GET /tasks/{id}` lo pasa a `FAILED`.

### Persistencia: checkpoints en Redis

Los checkpoints de LangGraph se guardan en Redis (`AsyncRedisSaver`, claves `checkpoint:*` y `checkpoint_write:*`, con `thread_id` = `job_id`), no en la memoria del worker. Por eso un job pausado en `WAITING_APPROVAL` sobrevive a un reinicio:

```powershell
# 1. lanzar un job que pida una orden y esperar a WAITING_APPROVAL (ver "Flujo con aprobación humana")
docker exec entrega-07-redis-1 redis-cli --scan --pattern "*<job_id>*"   # checkpoint:<job_id>:..., checkpoint_write:<job_id>:...
# 2. reiniciar el worker: el estado de la pausa no está en su memoria
docker compose restart worker
# 3. aprobar: otro proceso del worker reanuda desde el checkpoint y el job termina en DONE con la orden emitida
Invoke-RestMethod -Method Post "http://localhost:8000/tasks/<job_id>/approve" -ContentType 'application/json' -Body '{"approved": true}'
```

Se comprobó así con el LLM real: el job se pausó, se reinició el contenedor del worker, se aprobó y terminó en `DONE`.

**Vida de los checkpoints.** Tienen un TTL (`CHECKPOINT_TTL_MINUTES`, por defecto 1440 = 24 h, con renovación al leer) para que no se acumulen en Redis. Es también el **plazo máximo para aprobar** un job pausado: pasado ese tiempo el checkpoint expira y ya no se puede reanudar. El estado del job (`job:{id}`) tiene su propio TTL, `JOB_TTL_SECONDS`.

## Prueba de carga: 5 peticiones concurrentes

Con la API y el worker corriendo (el worker procesa hasta `WORKER_CONCURRENCY=5` jobs a la vez):

```powershell
.\.venv\Scripts\python scripts\load_test.py            # 5 peticiones simultáneas; -n para cambiar la cantidad
.\.venv\Scripts\python scripts\phoenix_report.py       # p50/p95/p99, costo por ejecución y tokens por nodo, según Phoenix
```

`load_test.py` lanza las peticiones con `asyncio.gather`, espera a que cada job termine y muestra la latencia de extremo a extremo medida por el cliente. Para repetir la medición desde cero, borrar el proyecto en Phoenix (`Invoke-WebRequest -Method Delete http://localhost:6006/v1/projects/entrega-07`) antes de lanzarla.

Las capturas se regeneran con `scripts/capture_screenshots.py` (opcional: `pip install playwright`; usa el Edge o Chrome instalados). Los valores exactos están en la salida de `phoenix_report.py`: la interfaz de Phoenix redondea el costo a `<$0.01`.

## Resultados de la corrida (modelo `gpt-6-luna`)

5 peticiones concurrentes, 5/5 en `DONE`; los `POST /tasks` respondieron en ≤ 450 ms mientras los agentes trabajaban.

| Métrica (según Phoenix) | Valor |
|---|---|
| Latencia p50 / **p95** / p99 | 20,8 s / **55,7 s** / 61,5 s |
| Costo total de las 5 ejecuciones | 0,0130 USD (86 391 tokens: 74 340 de entrada, 12 051 de salida) |
| **Costo por ejecución** | **0,0026 USD** |

> **Sobre el redondeo en las capturas:** la interfaz de Phoenix redondea los costos pequeños. En las capturas el costo de cada traza y de cada llamada al LLM aparece como `<$0.01`, y el total de la corrida como `$0.01`. Los valores de esta tabla (0,0130 USD en total, 0,0026 USD por ejecución) son los que calcula Phoenix sin redondear; se leen de su API con `scripts/phoenix_report.py`.

| Nodo | Llamadas al LLM | Tokens | % |
|---|---:|---:|---:|
| `analyst` | 14 | 34 828 | 40,3 % |
| `supervisor` | 19 | 25 142 | 29,1 % |
| `research` | 14 | 22 135 | 25,6 % |
| `synthesizer` | 5 | 4 286 | 5,0 % |

### Lectura del dashboard

- **El p95 lo marca una sola ejecución.** Cuatro jobs tardaron entre 17 y 27 s (8 llamadas al LLM, 8 000–17 000 tokens); el quinto tardó 63 s con 20 llamadas y 35 000 tokens. Con 5 muestras el p95 es casi el máximo, y el máximo está lejos de la mediana (p50 20,8 s).
- **La latencia se concentra en los reintentos del orquestador.** La traza lenta hizo 3 rondas de `research` y 3 de `analyst` (7 decisiones del Supervisor) en vez de 1 y 1 (3 decisiones): el Supervisor devolvió el trabajo a los especialistas por las guardas del módulo 6. Cada ronda extra suma llamadas al LLM, es decir, latencia y costo; esa ejecución gastó ≈ 2,8 veces los tokens (y el costo) de la media de las otras cuatro (≈ 0,005 USD frente a ≈ 0,002 USD).
- **`analyst` es el nodo que más tokens consume (40 %)**: es un agente con herramientas y cada vuelta con herramienta reenvía el historial al modelo. Le sigue `supervisor` (29 %), que se llama en cada paso y ve el resumen de todos los aportes, por lo que crece con el número de rondas. El `synthesizer` cuesta solo el 5 %.
- **Las herramientas no cuentan en la latencia**: `buscar_corpus` y `calcular` tardan milisegundos; el tiempo es del modelo.
- Cómo mejorarlo: limitar `MAX_REVISIONS`, acotar lo que el Supervisor reenvía y cachear los resultados de búsqueda reducirían el p95 y el costo.

### Evidencia (`screenshots/`)

| Archivo | Qué muestra |
|---|---|
| `01-trazas-latencia-costo.png` | Las 5 trazas, con latencia, tokens y costo por ejecución (redondeado a `<$0.01` por la interfaz), y el gráfico de percentiles |
| `02-traza-detalle-nodos.png` | Traza de la ejecución más lenta: árbol supervisor → research → analyst → …, con latencia, tokens y costo de cada llamada |
| `03-sesiones-por-job.png` | Una sesión de Phoenix por job (`session.id` = `job_id`) |
| `04-metricas-latencia-p95.png` | Metrics: latencia p50 / p75 / p90 / **p95** / p99 / max de la corrida |
| `05-metricas-costo.png` | Metrics: costo y tokens por modelo (`gpt-6-luna`); el tooltip del costo también está redondeado (`<$0.01`) |
| `06-spans-llm-modelo-costo.png` | Llamadas al LLM con el modelo y el costo total que calcula Phoenix (`$0.01`, redondeado) |
| `07-hitl-reanudacion-aprobada.png` | Traza de un job con aprobación humana: el grafo reanuda y ejecuta `execute_action` |
| `08-ui-aprobacion-pendiente.png` | Página web: job en `WAITING_APPROVAL` con la orden propuesta y los botones Aprobar / Rechazar |
| `09-ui-orden-emitida.png` | Página web: el mismo job tras aprobar, en `DONE` con la orden emitida |
| `load_test.json` | Salida del script de carga (latencias medidas por el cliente) |

El costo lo calcula Phoenix solo, a partir de los tokens de entrada y salida de cada span y de su tabla de precios por modelo; `gpt-6-luna` ya figura en ella, así que no hizo falta configurar precios. Si usás un modelo que Phoenix no conoce, el costo aparece vacío: se agrega en *Settings → Models* de Phoenix con su precio por millón de tokens.

## Variables de entorno

Ver [`.env.example`](.env.example). Las principales: `OPENAI_API_KEY`, `REDIS_URL`, `PHOENIX_COLLECTOR_ENDPOINT` (vacío desactiva las trazas), `WORKER_CONCURRENCY`, `JOB_TIMEOUT_SECONDS`.

## Pruebas

```powershell
.\.venv\Scripts\python -m pytest
```

Usan un modelo falso con respuestas guionadas y `fakeredis`: no gastan tokens ni necesitan Redis. Cubren el encolado, los estados, `FAILED` por excepción y por timeout, el job perdido, la pausa/reanudación/rechazo del HITL, las 5 ejecuciones concurrentes del worker y el orquestador heredado del módulo 6.

## Decisiones y límites

- **Cola propia en Redis (lista + `BRPOP`) en vez de `arq`/Celery**: `arq` exige `redis<6` y `langgraph-checkpoint-redis` exige `redis>=6.3`; no pueden convivir. La cola es simple y suficiente aquí; no reentrega un mensaje si el worker muere justo después de sacarlo (el job queda `FAILED` por el latido).
- **Phoenix sin autenticación** (`PHOENIX_ENABLE_AUTH=false`) porque es un entorno local de práctica. En producción, activarla y pasar la clave al colector.
- La orden de reposición es **simulada**: se registra en el estado del job y en la respuesta; no hay proveedor real.
- La API no tiene autenticación; en producción haría falta, sobre todo en `/approve`.
