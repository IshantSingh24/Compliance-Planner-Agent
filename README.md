# Compliance Planner Agent

Structured compliance planning engine for Indian algorithmic-trading and research-analyst regulations across **16 SEBI and NSE regulatory circulars and regulations**. Given a business scenario in plain English, the service produces an actionable compliance plan, highlights prohibited activities alongside compliant alternatives, and isolates regulatory gaps that remain unsettled—with every requirement backed by document, page, and verbatim quote citations.

---

## Core Design Principles

- **Precedence-Aware Document Corpus**: Regulatory filings evolve rapidly through corrigenda, FAQs, consolidated circulars, and amendments. Rather than inferring precedence at query time from raw dates alone, `documents/manifest.yaml` explicitly models `in_force`, `superseded`, `uncertain`, `superseded_by`, `amended_by`, `reproduces`, and `subordinate_to` relationships, enforcing an optional `AS_OF_DATE`.
- **Self-Contained Hybrid Retrieval**: No external vector service is required. Ingestion extracts text page-by-page across PDF and Word files, removes strikethrough redlines and footnote boilerplate, applies Tesseract OCR where needed, chunks by numbered clause boundaries, and indexes locally with BM25 + dense vector embeddings (`BAAI/bge-base-en-v1.5`).
- **Source-Label Grounding & Deterministic Audits**: During drafting, the model may only cite indexed sources by surrogate ID (`S1`, `S2`, ...). Post-generation checks resolve those labels back to exact PDF/DOCX pages and quotes using fuzzy sequence matching, audit claim support against source text, re-query tentative open questions to confirm they are genuinely unsettled, and deterministically fix actor/party mismatches.
- **Config-Driven Multi-Provider Gateway**: Any OpenAI-compatible or Anthropic Messages endpoint can be plugged in via `config/models.yaml` with per-model pricing, timeout, RPM/TPM sliding-window admission, automatic fallback routing, and strict per-request and global USD spend reservations.

---

## Request Execution Flow

`POST /v1/plan` execution and background workflows (`docs/diagram/workflows.excalidraw`):

![System Workflows](docs/images/workflows.png)

```text
Client (Web UI / SDK / REST)
   │
   ▼
POST /v1/plan  ──▶  Validate Request (10–4000 chars) + Effective USD Budget Cap
   │
   ▼
Exact-Match LRU Cache + Single-Flight Coalescing (SHA-256)
   │ [miss]
   ├──▶ [1] Query Expansion       : Generate 4–6 targeted queries from live document catalog
   ├──▶ [2] Hybrid Retrieval      : Filter in-force docs, fuse BM25 + cosine via RRF (24k budget)
   │                                Optional Jina rerank when JINA_API_KEY is set
   ├──▶ [3] Grounded Drafting     : Emit DraftPlan JSON using source labels (S1..Sn)
   └──▶ [4] 5-Pass Verification   :
           • Verbatim quote matching & exact page resolution (rapidfuzz >= 90)
           • Independent quote-to-claim support verification
           • Targeted store re-search to settle candidate open questions
           • Deterministic registration-party correction (Broker / Exchange / SEBI)
           • Open-question taxonomy filtering (retain genuine regulatory gaps)
```

---

## System Architecture

![Low-Level Design](docs/images/lld.png)

*Editable Excalidraw sources live in [docs/diagram/workflows.excalidraw](docs/diagram/workflows.excalidraw) and [docs/diagram/lld.excalidraw](docs/diagram/lld.excalidraw).*

### 1. Document Registry & Ingestion (`documents/`, `src/compliance_agent/ingest/`, `store.py`)
- **`manifest.py`**: Loads `documents/manifest.yaml`, propagates post-publication amendments onto consolidated circulars, hides future/superseded filings from retrieval, and attaches provenance notes describing which prevailing circular governs conflicts.
- **`pdf_reader.py`, `docx_reader.py`, `redlines.py`, `ocr.py`**: Preserves page indices, ignores deleted strikethrough spans and footnote clutter in amended PDFs, runs OCR on embedded scanned tables/images when selectable text is empty, and appends structured `[TABLES]` blocks.
- **`chunker.py`, `embedder.py`, `store.py`**: Segments documents along legal clause boundaries (`500–1,600` chars) while preserving hierarchical section headers, stores `chunks.jsonl` + normalized `embeddings.npy`, and scores queries via `0.45 * BM25 + 0.55 * Cosine` combined using weighted Reciprocal Rank Fusion (`RRF`).

### 2. Model Routing, Rate Limiting & Cost Accounting (`src/compliance_agent/providers/`)
- **`registry.py` & `transport.py`**: Reads `config/models.yaml` (skipping entries whose `api_key_env` is unset), translates requests for both `openai` Chat Completions and `anthropic` Messages APIs (including prompt caching where configured), strips `<think>` traces/code fences, and repairs minor JSON syntax issues.
- **`limiter.py`**: 60-second sliding-window `ModelLimiter` reserving 1 request slot + estimated input/output tokens atomically on dispatch, then reconciling to actual provider token counts.
- **`meter.py` & `router.py`**: Reserves worst-case USD spend before executing calls under async locks so parallel load never exceeds `PER_REQUEST_CAP_USD`, request `max_cost_usd`, or `TOTAL_BUDGET_USD`. If rate-limit wait exceeds `RATE_LIMIT_MAX_WAIT_S` or an upstream errors/times out, calls fail over cleanly along the configured fallback chain.

### 3. API, Python SDK & Web Workbench (`server.py`, `client/`, `frontend/`)
- **FastAPI Service (`src/compliance_agent/server.py`)**: Serves `/health`, `POST /v1/plan` (setting `X-Cache` and `X-Request-ID`), and `/v1/history` SQLite CRUD endpoints, plus compiled frontend static assets at `/`.
- **Typed Python SDK (`client/`)**: Installable standalone package (`compliance-agent-client`) offering synchronous `ComplianceAgentClient` and async `AsyncComplianceAgentClient`, Pydantic models, automatic retry handling on transient/rate-limit responses, and typed exception classes (`BudgetExceededError`, `RateLimitedError`, `UpstreamTimeoutError`, etc.).
- **Web Workbench (`frontend/`)**: React 19 + TypeScript + Tailwind CSS UI featuring a daylight paper palette with dark slate theme toggle, searchable saved-runs archive drawer, budget-cap presets, 4-stage pipeline status tracker, section-filtered assessment findings (`All`, `Compliance Plan`, `Prohibited`, `Open Questions`), expandable quote disclosures, and one-click Markdown export.

---

## Project Layout

```text
config/
  models.yaml                 Model endpoints, pricing per 1M tokens, RPM/TPM limits, sampling params
  selected.yaml               Active per-step model chains and fallbacks (written by optimize)
docs/
  architecture.md             Detailed architecture notes and diagrams
  diagram/                    Excalidraw workflow & LLD diagrams (workflows.excalidraw, lld.excalidraw)
  images/                     Rendered PNG previews (architecture.png, workflows.png, lld.png)
documents/                    16 SEBI/NSE regulatory PDF & DOCX filings + manifest.yaml
eval/
  scenarios.jsonl             31 annotated evaluation scenarios with gold key points & evidence
  run.py                      Shortcut runner forwarding to `compliance_agent.cli eval`
optimize.py                   Top-level script wrapper for `compliance_agent.cli optimize`
src/compliance_agent/
  ingest/                     PDF/DOCX extractors, redline filter, OCR, clause chunker, embeddings
  providers/                  HTTP adapters, sliding-window limiters, cost meter, fallback router
  tuning/                     Budgeted search across model combinations (`optimize`)
  agent.py                    Decompose -> retrieve -> draft -> 5-stage verification pipeline
  benchmark.py                Retrieval, judged end-to-end, cache, and parallel load harness
  citations.py                Deterministic verbatim quote matcher and page locator
  cli.py                      Unified CLI (`ingest`, `ask`, `eval`, `optimize`, `load-bench`, ...)
  manifest.py                 Document precedence graph and AS_OF_DATE resolution
  reranker.py                 Optional Jina cross-encoder passage reranker
  response_cache.py           Config-fingerprinted LRU/TTL cache with single-flight coalescing
  run_history.py              SQLite persistence for web UI runs
  server.py                   FastAPI service + error normalization + frontend static mount
client/                       Installable sync & async Python SDK + unit tests
frontend/                     React + Vite + Tailwind regulatory workbench UI
tests/                        Backend, ingestion, gateway, precedence, eval, and contract tests
```

---

## Running the Service

### 1. Docker Compose (One-Command Service)

```bash
cp .env.example .env          # Add at least one configured provider key (NVIDIA_API_KEY, GROQ_API_KEY, or ANTHROPIC_API_KEY)
docker compose up --build     # Builds UI, ingests index, serves FastAPI + Web UI at http://localhost:8000
```

Verify the running service:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{
    "scenario": "A fintech app without SEBI registration wants to route client orders through one shared broker API key.",
    "max_cost_usd": 0.05
  }'
```

### 2. Local Development (`uv`)

Prerequisites: Python `3.12+` (`<3.14`), [`uv`](https://docs.astral.sh/uv/), Node `20+` (if rebuilding the UI), and optional `tesseract-ocr` for image-based PDF fallback tests.

```bash
uv sync
cp .env.example .env

# Build local hybrid index (chunks + BAAI/bge-base-en-v1.5 embeddings)
uv run python -m compliance_agent.cli ingest

# Run an interactive CLI query
uv run python -m compliance_agent.cli ask \
  "A stockbroker wants to let retail clients run their own Python strategies through its trading API." \
  --show-sources

# Launch FastAPI locally
uv run uvicorn compliance_agent.server:app --host 0.0.0.0 --port 8000
```

To build or run the frontend separately during development:

```bash
(cd frontend && npm ci && npm run build)   # Emits frontend/dist for FastAPI static serving
(cd frontend && npm run dev)                # Vite dev server on :5173 proxying /v1 & /health -> :8000
```

---

## Configuring Models & Cost Controls

1. Define model entries in [config/models.yaml](config/models.yaml):
   Each entry specifies `id`, `api` (`openai` or `anthropic`), `base_url`, `api_key_env`, upstream `model`, `price_per_million_tokens` (`input` / `output`), and `limits` (`requests_per_minute`, `tokens_per_minute`).
2. Supply keys via `.env` (models missing their environment key are ignored cleanly at startup).
3. Configure limits and routing behavior via environment variables:
   - `PER_REQUEST_CAP_USD` / `DEFAULT_MAX_COST_USD` (`auto` or fixed USD limit)
   - `TOTAL_BUDGET_USD` (service-wide budget ceiling across concurrent requests)
   - `RATE_LIMIT_MAX_WAIT_S` / `REQUEST_TIMEOUT_S` / `MAX_RETRIES`
   - `SELECTED_CONFIG` (path to per-step overrides written by `optimize`, e.g., `config/selected.yaml`)
   - `JUDGE_MODEL_ID` (judge model ID from `config/models.yaml` used by `eval` and `optimize`)

---

## Evaluation, Tuning & Load Testing

The benchmark suite in `eval/scenarios.jsonl` contains **31 scenarios** spanning `plan` (`10`), `not_allowed` (`12`), `amended` (`9`), `unsettled` (`5`), and held-out (`6`) cases. It measures retrieval source/evidence recall, key-point coverage, forbidden-claim rate, hallucination rate, open-question handling, USD cost per answer, and p50/p95 latency.

```bash
# Score retrieval across all 31 scenarios
uv run python -m compliance_agent.cli eval --retrieval-only --label retrieval-check

# Run full end-to-end judged evaluation (uses JUDGE_MODEL_ID from .env or --judge)
uv run python -m compliance_agent.cli eval --label full-run --judge gpt-oss-120b

# Search cheapest model combination per step under a search budget
uv run python -m compliance_agent.cli optimize \
  --eval eval/scenarios.jsonl \
  --min-quality 0.8 \
  --budget-usd 5

# Benchmark >=25 concurrent requests through the router & cache
uv run python -m compliance_agent.cli load-bench --concurrency 25 --primary nemotron-super --fallback nemotron-nano
uv run python -m compliance_agent.cli cache-bench --concurrency 25
```

`optimize` writes the selected model mapping to `config/selected.yaml` and every evaluated combination to `reports/optimize.csv`.

---

## Python Client SDK (`client/`)

```bash
pip install ./client
```

```python
from compliance_agent_client import (
    AsyncComplianceAgentClient,
    ComplianceAgentClient,
    PlanRequest,
)

req = PlanRequest(
    scenario="A broker wants to let retail clients run self-written Python algos over its API.",
    max_cost_usd=0.05,
)

with ComplianceAgentClient("http://localhost:8000") as client:
    plan = client.plan(req)

async with AsyncComplianceAgentClient("http://localhost:8000") as client:
    plan = await client.plan(req)
```

---

## API Reference

- **`GET /health`** -> `{"status": "ok"}`
- **`POST /v1/plan`**
  - Request: `{"scenario": "...", "max_cost_usd": 0.05}` (`max_cost_usd` optional)
  - Response `200`: `plan`, `not_allowed`, `open_questions`, and `usage` (`cost_usd`, `input_tokens`, `output_tokens`, `latency_ms`, `models`), with `X-Cache` and `X-Request-ID` headers.
- **`GET /v1/history`**, **`POST /v1/history`**, **`GET /v1/history/{id}`**, **`DELETE /v1/history/{id}`** -> SQLite history store endpoints used by the web workbench.
- **Errors**: Consistent JSON envelope `{"error": {"type": "...", "message": "..."}}` (`422` `invalid_request`, `402` `budget_exceeded`, `429` `rate_limited`, `502` `upstream_error` / `upstream_rejected` / `model_output_invalid`, `503` `service_unavailable`, `504` `upstream_timeout`).

---

## Verification & Tests

```bash
# Backend unit, gateway, precedence, eval-set, and API tests
uv run pytest

# Install SDK and run client tests
pip install ./client
pytest client/tests

# Frontend lint, unit tests, and production bundle
(cd frontend && npm run lint && npm test && npm run build)
```
