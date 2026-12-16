# Compliance Planner Agent

Evidence-grounded compliance planner for Indian algorithmic-trading and research-analyst rules across **16 SEBI and NSE regulatory documents**. Given a business scenario, it outputs required `plan` steps, prohibited practices (`not_allowed`) with compliant alternatives, and `open_questions`—every claim verified against document, page, and verbatim quote citations.

---

## Workflows & Design

![System Workflows](docs/images/workflows.png)
*Editable source: [docs/diagram/workflows.excalidraw](docs/diagram/workflows.excalidraw)*

![Low-Level Design](docs/images/lld.png)
*Editable source: [docs/diagram/lld.excalidraw](docs/diagram/lld.excalidraw)*

- **Ingestion & Precedence (`ingest/`, `manifest.py`, `store.py`)**: Extracts PDF/DOCX pages with redline/footnote cleanup and Tesseract OCR, chunks by legal clauses, enforces `documents/manifest.yaml` precedence (`in_force`, `superseded`, `uncertain`, `AS_OF_DATE`), and indexes via local `BM25` + `BAAI/bge-base-en-v1.5` embeddings (`RRF` + optional Jina rerank).
- **Pipeline & Verification (`agent.py`, `citations.py`)**: Expands 4–6 search queries -> retrieves up to 24k source chars -> drafts with surrogate `S#` source labels -> verifies verbatim quotes (`rapidfuzz >= 90`), checks claim support, re-queries tentative open questions, repairs actor mismatches, and filters gaps.
- **Model Gateway & Cache (`providers/`, `response_cache.py`)**: Config-driven `openai` & `anthropic` routing via `config/models.yaml`, sliding-window 60s RPM/TPM limits (`ModelLimiter`), async USD budget reservation/settlement (`CostMeter`), automatic fallback, and SHA-256 single-flight response caching.
- **Service, SDK & Web UI (`server.py`, `client/`, `frontend/`)**: FastAPI REST service with SQLite run archive (`/v1/history`), typed sync/async Python SDK, and a React + Tailwind workbench UI served at `/`.

---

## Quick Start

### Docker Compose

```bash
cp .env.example .env          # add provider API key(s)
docker compose up --build     # builds UI, verifies pre-built index (or ingests on change), serves on http://localhost:8000
```

```bash
curl -X POST http://localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario": "A fintech app without SEBI registration wants to route orders via one shared broker API key.", "max_cost_usd": 0.05}'
```

### Local (`uv`)

Requires Python `3.12–3.13`, `uv`, Node `20+` (for UI builds), and optional `tesseract-ocr`.

```bash
uv sync && cp .env.example .env
uv run python -m compliance_agent.cli ingest        # verifies hash / re-indexes changed docs (--force for full rebuild)
uv run python -m compliance_agent.cli ask "A broker wants to let retail clients run Python algos via API." --show-sources
uv run uvicorn compliance_agent.server:app --host 0.0.0.0 --port 8000
```

```bash
(cd frontend && npm ci && npm run build)   # build Web UI for FastAPI static mount
```

---

## Configuration

- **Models (`config/models.yaml`)**: Configure OpenAI-compatible or Anthropic endpoints (`id`, `api`, `base_url`, `api_key_env`, `model`, `price_per_million_tokens`, `limits`). Models without their env key are skipped automatically.
- **Spend, Limits & Dates (`.env`)**: Set `PER_REQUEST_CAP_USD`, `TOTAL_BUDGET_USD`, `RATE_LIMIT_MAX_WAIT_S`, `REQUEST_TIMEOUT_S`, `JUDGE_MODEL_ID`, `SELECTED_CONFIG` (defaults to `config/selected.yaml`), and `AS_OF_DATE` (`YYYY-MM-DD`, defaults to today for [manifest.yaml](documents/manifest.yaml) precedence).
- **Precedence & Page Numbers**: Active circulars override superseded ones (`in_force` / `superseded` / `uncertain` for redlined Draft 16, plus `subordinate_to` and `reproduces` links in `documents/manifest.yaml`). PDF citations use 1-based PDF pages; `.docx` annexures use sequential 1-based page numbers split on Word rendered/explicit page breaks.

---

## Evaluation, Tuning & Load Bench

`eval/scenarios.jsonl` contains **31 scenarios** across `plan`, `not_allowed`, `amended`, `unsettled`, and held-out cases.

```bash
# Retrieval recall across all scenarios
uv run python -m compliance_agent.cli eval --retrieval-only --label ret

# Full judged evaluation (uses JUDGE_MODEL_ID or --judge; `python -m eval.run` also works)
uv run python -m eval.run --label run --judge gpt-oss-120b

# Search cheapest model chain per step -> writes config/selected.yaml & reports/optimize.csv
uv run python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 25+ parallel load & cache benchmarks
uv run python -m compliance_agent.cli load-bench --concurrency 25 --primary nemotron-super --fallback nemotron-nano
uv run python -m compliance_agent.cli cache-bench --concurrency 25
```

- **Metrics**: `accuracy` combines judge-verified `key_points` coverage, required section/behavior flags, and penalties for `must_not_include` / `must_not_rely_on` violations; `hallucination_rate` is the fraction of final claims whose quote fails fuzzy/support checks; optimizer quality is `quality = accuracy * (1 - hallucination_rate)`; `cost_per_answer_usd` and `p50`/`p95` latency come from settled gateway telemetry.

---

## Python SDK & API

```bash
pip install ./client
```

```python
from compliance_agent_client import ComplianceAgentClient, PlanRequest

with ComplianceAgentClient("http://localhost:8000") as client:
    res = client.plan(PlanRequest(scenario="A broker wants to let retail clients run algos via API.", max_cost_usd=0.05))
```

*(Also exposes `AsyncComplianceAgentClient`, retries, and typed exceptions in `compliance_agent_client.exceptions`.)*

- **`GET /health`** -> `{"status": "ok"}`
- **`GET /v1/models`** -> loaded model metadata, `usable` key status, and active `understand`/`draft`/`verify` model chains (never exposes secret values).
- **`POST /v1/plan`** -> accepts `{"scenario", "max_cost_usd"}`, returns `plan`, `not_allowed`, `open_questions`, `usage` (`X-Cache`, `X-Request-ID`).
- **`/v1/history`** (`GET`, `POST`, `GET /{id}`, `DELETE /{id}`) -> saved Web UI runs in SQLite.
- **Error Responses**: All errors return `{"error": {"type", "message"}}` (`422` `invalid_request`, `402` `budget_exceeded`, `429` `rate_limited`, `502` `upstream_error` / `upstream_rejected` / `model_output_invalid`, `503` `service_unavailable`, `504` `upstream_timeout`, `500` `internal_error`).

---

## Tests

```bash
docker compose run --rm planner pytest                             # full backend & OCR tests in Docker
uv run pytest                                                    # local backend & API suites
pip install ./client && pytest client/tests                      # Python SDK suite
(cd frontend && npm run lint && npm test && npm run build)       # frontend lint, Vitest & bundle
```

---

## Troubleshooting

- **OCR test fails locally**: Install `tesseract-ocr` on the host, or run `docker compose run --rm planner pytest` where Tesseract is pre-installed.
- **Service starts but `/v1/plan` returns `503 service_unavailable`**: No configured model has its API key set in `.env`; add at least one key and retry.
- **Frequent fallback to weaker models or `429`**: Increase `RATE_LIMIT_MAX_WAIT_S` (e.g. `60`) in `.env` so requests wait for primary capacity rather than switching immediately.
- **Swapped `config/models.yaml` entries**: Re-run `python -m optimize` so `config/selected.yaml` matches the current registry (stale selections log a warning and fall back to default chains).
- **Docker container `502` / DNS resolution failure on `127.0.0.53` or IPv6/NAT64 Linux hosts**: `docker-compose.yml` sets `build.network: host` for builds; if runtime bridge containers cannot resolve outbound API hosts on an IPv6-only/NAT64 Linux host, run with `--network=host` (`docker run --rm --network=host --env-file .env -v ./config:/app/config -v ./reports:/app/reports compliance-planner-main-planner`) or configure Docker daemon DNS/IPv6.
