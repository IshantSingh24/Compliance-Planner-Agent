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
docker compose up --build     # builds UI, ingests index, serves API + UI on http://localhost:8000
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
uv run python -m compliance_agent.cli ingest
uv run python -m compliance_agent.cli ask "A broker wants to let retail clients run Python algos via API." --show-sources
uv run uvicorn compliance_agent.server:app --host 0.0.0.0 --port 8000
```

```bash
(cd frontend && npm ci && npm run build)   # build Web UI for FastAPI static mount
```

---

## Configuration

- **Models (`config/models.yaml`)**: Configure OpenAI-compatible or Anthropic endpoints (`id`, `api`, `base_url`, `api_key_env`, `model`, `price_per_million_tokens`, `limits`). Models without their env key are skipped automatically.
- **Spend & Limits (`.env`)**: Set `PER_REQUEST_CAP_USD`, `TOTAL_BUDGET_USD`, `RATE_LIMIT_MAX_WAIT_S`, `REQUEST_TIMEOUT_S`, `JUDGE_MODEL_ID`, and `SELECTED_CONFIG` (defaults to `config/selected.yaml`).

---

## Evaluation, Tuning & Load Bench

`eval/scenarios.jsonl` contains **31 scenarios** across `plan`, `not_allowed`, `amended`, `unsettled`, and held-out cases.

```bash
# Retrieval recall across all scenarios
uv run python -m compliance_agent.cli eval --retrieval-only --label ret

# Full judged evaluation (uses JUDGE_MODEL_ID or --judge)
uv run python -m compliance_agent.cli eval --label run --judge gpt-oss-120b

# Search cheapest model chain per step -> writes config/selected.yaml & reports/optimize.csv
uv run python -m compliance_agent.cli optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 25+ parallel load & cache benchmarks
uv run python -m compliance_agent.cli load-bench --concurrency 25 --primary nemotron-super --fallback nemotron-nano
uv run python -m compliance_agent.cli cache-bench --concurrency 25
```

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
- **`POST /v1/plan`** -> accepts `{"scenario", "max_cost_usd"}`, returns `plan`, `not_allowed`, `open_questions`, `usage` (`X-Cache`, `X-Request-ID`); errors return `{"error": {"type", "message"}}`.
- **`/v1/history`** (`GET`, `POST`, `GET /{id}`, `DELETE /{id}`) -> saved Web UI runs in SQLite.

---

## Tests

```bash
uv run pytest                                                    # backend & API suites
pip install ./client && pytest client/tests                      # Python SDK suite
(cd frontend && npm run lint && npm test && npm run build)       # frontend lint, Vitest & bundle
```
