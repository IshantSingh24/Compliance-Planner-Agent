# Compliance Planner Agent

Think of Indian algo-trading rules like a nested patch stack: SEBI circulars set baseline rules, NSE operational circulars fill in engineering details, corrigenda quietly revise specific annexes, old FAQs remind you circulars outrank them, and at least one PDF hides crucial sentences inside images while another is a 244-page tracked-changes draft.

Given any business scenario (for a stockbroker, research analyst, fintech vendor, or retail trader), **Compliance Planner Agent** searches only the **16 provided SEBI & NSE circulars/regulations (~640 pages)** and returns a grounded compliance plan:

- **`plan`** — the steps and conditions required to run legally, plus *why* each step applies.
- **`not_allowed`** — anything in the scenario that the rules forbid, paired with the closest legal alternative.
- **`open_questions`** — points the provided documents genuinely leave unanswered (instead of guessing).

Every `plan` step and `not_allowed` item carries verified **`(document, page, quote)`** citations checked deterministically against extracted page text.

| At a glance | Value |
| --- | --- |
| **Regulatory corpus** | 16 SEBI/NSE documents (14 PDFs + 2 Word `.docx` annexures) → `1,497` chunks (`160` tables) |
| **Evaluated suite** | `31` scenarios (`10` plan, `12` not allowed, `9` amended, `5` unsettled; `6` holdouts) |
| **Selected pipeline (`eval31`, judge `gpt-oss-120b`)** | **`91.9%`** accuracy (`0.895` quality), **`2.6%`** hallucination (`14/532` claims), **`$0.00469`**/answer, `54.8s` p50 |
| **Fresh-clone Docker build & boot** | **`~20.6s`** (pre-built Tesseract index checked by SHA-256 in `~3.5s`) |

---

## 1. Why Regulatory QA Breaks Naive RAG (and What This Repo Fixes)

Throwing raw PDFs at a generic vector database fails immediately on this corpus for four concrete reasons:

1. **Image-hidden clauses (`03_NSE_2025-05-05_Implementation-Standards.pdf`)**
   Rules such as *"below 10 OPS shall also be tagged as 'Algo'"* live inside embedded raster images with zero extracted text. `ingest/ocr.py` scans empty image boxes (`y0 > 95`, `w > 30`, `h > 8`) at `300 DPI` via Tesseract, plus a `220 DPI` full-page fallback for low-text pages.
2. **Struck-out text in a tracked-changes draft (`16_SEBI_2026-06_Trading-Software-and-2FA.pdf`)**
   Document 16 is a 244-page redline mixing struck-out and inserted text with no issue number. `ingest/redlines.py` detects thin colored strike strokes and removes struck characters before chunking, while `documents/manifest.yaml` marks the whole file `uncertain` so it sorts last and never overrides an in-force circular.
3. **Superseded circulars & conflicting dates**
   Circular `11` replaces `10`, Regulation `14` replaces `13`, Corrigendum `08` amends Annexures `05` and `06`, Circular `12` restricts `03` static-IP usage to genuine tech-savvy clients, and FAQ `09` explicitly yields to circulars. All precedence relationships live in [documents/manifest.yaml](documents/manifest.yaml) — never hardcoded inside prompts — and respect `AS_OF_DATE`.
4. **Footnotes, Word pagination, and wide tables**
   `ingest/pdf_reader.py` detects modal body font size per PDF to strip bottom-page furniture and smaller trailing footnotes. `ingest/docx_reader.py` splits `.docx` files on explicit and Word-rendered page breaks into sequential 1-based page numbers, and `ingest/chunker.py` preserves tables inside `<= 1,600`-char header-repeated Markdown chunks.

---

## 2. How a Request Flows Through the System

### Workflow & Low-Level Architecture

![System Workflows](docs/images/workflows.png)
*Editable Excalidraw source: [docs/diagram/workflows.excalidraw](docs/diagram/workflows.excalidraw)*

![Low-Level Design](docs/images/lld.png)
*Editable Excalidraw source: [docs/diagram/lld.excalidraw](docs/diagram/lld.excalidraw)*

Every `POST /v1/plan` call runs four clear stages (detailed module notes in [docs/architecture.md](docs/architecture.md)):

1. **Understand (`agent.py`)**
   A model breaks the scenario into actors, activities, and **4–6 targeted search queries**, aided by a compact table of contents of in-force documents. Bounded to 20% of `REQUEST_TIMEOUT_S`.
2. **Retrieve (`store.py`, no LLM)**
   Each query runs hybrid retrieval (`rank_bm25` + local `BAAI/bge-base-en-v1.5` cosine similarity) over `in_force` documents only (`superseded` circulars `10` & `13` are filtered out pre-retrieval). Lists fuse via weighted Reciprocal Rank Fusion (`RETRIEVE_RRF_K = 15`), optional hosted reranking (`reranker.py`), and pack up to **`24,000` characters** of evidence (`uncertain` Draft 16 sorted last).
3. **Draft (`agent.py`)**
   The drafting model sees **surrogate labels `[S1]`, `[S2]`, ...** instead of real file names or page numbers, so it physically cannot invent a PDF filename or page number from memory.
4. **Verify & Repair (`citations.py`, `agent.py`)**
   - **Code quote match (`rapidfuzz >= 90`)**: aligns every quoted excerpt back to exact page offsets, fixes swapped `[S#]` tags automatically, and drops ungrounded claims.
   - **Claim-support judge pass**: asks a lightweight model whether the kept verbatim quote actually backs the claim.
   - **Open-question & actor audit**: re-queries tentative open questions against the index to catch points the first pass missed, fixes broker-vs-exchange party confusion, and drops empty filler questions.

---

## 3. Quick Start

### Option A: Docker Compose (Recommended — Zero Host Dependencies)

You only need **Docker + Docker Compose**. Everything (Node Web UI build, Python 3.13, `tesseract-ocr`, embedding cache, and index verification) runs inside the container.

```bash
cp .env.example .env          # add NVIDIA_API_KEY, GROQ_API_KEY, or ANTHROPIC_API_KEY
docker compose up --build     # builds UI, checks SHA-256 index, serves API + UI at http://localhost:8000
```

Test a live scenario right away:

```bash
curl -X POST http://localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario": "A fintech app without SEBI registration wants to route orders via one shared broker API key.", "max_cost_usd": 0.05}'
```

Open **`http://localhost:8000/`** in your browser for the React workbench UI (scenario presets, inline verified citations, token/USD telemetry, and saved run history).

> **Why Docker rebuilds stay fast (~20s):** The repository includes a Tesseract-complete [data/index/](data/index) (`chunks.jsonl`, `embeddings.npy`, `meta.json` — `~5.9 MB`). During `cli ingest`, `store.py` checks `corpus_sha256`, `manifest_sha256`, and `ocr_engine`; if nothing changed, ingestion finishes in ~`3.5s`. Add or edit a document in `documents/` and it automatically re-extracts while reusing embeddings for unchanged chunks (`--force` recomputes everything). Note: on a brand-new host with zero Docker layer cache, the first image build will also download base OS/Python/Node packages and `BAAI/bge-base-en-v1.5` (`~209 MB`) once.

### Option B: Local Python + Web UI (`uv`)

Requires Python `3.12–3.13`, [`uv`](https://docs.astral.sh/uv/), Node `20+` (for UI builds), and optional `tesseract-ocr` (needed only if rebuilding OCR chunks or running the Doc 03 OCR test outside Docker).

```bash
uv sync && cp .env.example .env
uv run python -m compliance_agent.cli ingest        # verifies SHA-256 or rebuilds (--force for full pass)
uv run python -m compliance_agent.cli ask \
  "A broker wants to let retail clients run Python algos via API." --show-sources
uv run uvicorn compliance_agent.server:app --host 0.0.0.0 --port 8000
```

To build the static React frontend served at `/`:

```bash
(cd frontend && npm ci && npm run build)
```

---

## 4. Repository Map

```text
├── config/
│   ├── models.yaml              # OpenAI-compatible & Anthropic model catalog + pricing + RPM/TPM limits
│   ├── selected.yaml            # Auto-generated step -> model routing chosen by `optimize`
│   └── experiments/             # Alternative provider config presets
├── documents/
│   ├── manifest.yaml            # Authoritative precedence, amendments, subordinate & as_of rules
│   └── 01..16_*                 # 16 SEBI & NSE regulatory files (~640 pages)
├── data/
│   └── index/                   # Pre-built Tesseract-OCR index (`chunks.jsonl`, `embeddings.npy`, `meta.json`)
├── src/compliance_agent/
│   ├── ingest/                  # pdf_reader, docx_reader, ocr, redlines, chunker, embedder
│   ├── providers/               # OpenAI/Anthropic transport, sliding-window ModelLimiter, CostMeter, Router
│   ├── tuning/                  # Budgeted pilot -> full optimizer (`optimize`) & CSV/YAML writers
│   ├── agent.py                 # 4-stage pipeline, RRF source packing, prompts, support/gap audits
│   ├── benchmark.py             # Evaluation runner & external-judge scoring
│   ├── citations.py             # rapidfuzz>=90 span extractor & page locator
│   ├── judge_audit.py           # Blind worksheet sampler & human-agreement export
│   ├── manifest.py              # Precedence resolver & reliance note formatter
│   ├── response_cache.py        # SHA-256 single-flight async deduplication cache
│   ├── reranker.py              # Optional Jina cross-encoder reranking hook
│   ├── run_history.py           # SQLite persistence for Web UI saved runs
│   ├── runtime.py               # Registry/selected-chain resolution & auto cost bounds
│   ├── server.py                # FastAPI REST endpoints, error envelopes, X-Request-ID & UI mount
│   └── store.py                 # Extraction, SHA-256/incremental cache, BM25 + dense hybrid search
├── client/                      # Standalone installable Python SDK (`pip install ./client`)
├── frontend/                    # React + TypeScript + Tailwind workbench UI
├── eval/
│   ├── scenarios.jsonl          # 31 compliance evaluation scenarios with key points & citations
│   └── run.py                   # Entry point for `python -m eval.run`
├── reports/
│   ├── optimize.csv             # Every combination evaluated during model optimization
│   └── eval.csv                 # Per-scenario metrics from `eval31`
├── tests/                       # 200 backend, ingestion/OCR, gateway concurrency & contract tests
├── docker-compose.yml
├── Dockerfile
└── .env.example
```

---

## 5. Configuration & Plugging In Your Own Models

### Adding or Swapping Models (`config/models.yaml`)

No code changes are needed to swap providers or add models. Every entry supports `openai` (any Chat Completions endpoint — OpenAI, NVIDIA NIM, Groq, Ollama, OpenRouter, etc.) or `anthropic` (Messages API):

```yaml
models:
  - id: my-fast-model
    api: openai                          # openai | anthropic
    base_url: https://api.example.com/v1
    api_key_env: MY_PROVIDER_KEY         # env var name read at runtime
    model: provider/model-name
    price_per_million_tokens: {input: 0.15, output: 0.60}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
    # optional: timeout_s, sampling {temperature, top_p, seed}, extra_body
```

- Models whose `api_key_env` is unset are cleanly skipped at dispatch time.
- Active routing comes from [config/selected.yaml](config/selected.yaml). If you replace `config/models.yaml` with different IDs before re-running `optimize`, [runtime.py](src/compliance_agent/runtime.py) logs a warning and automatically builds fallback chains from your new `models.yaml`.

### Environment Variables (`.env`)

See [.env.example](.env.example) for the full annotated list. Key knobs:

| Variable | Purpose | Default / Example |
| --- | --- | --- |
| `NVIDIA_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY` | Provider keys referenced by `api_key_env` | unset |
| `DEFAULT_MAX_COST_USD` / `PER_REQUEST_CAP_USD` | Per-request spend cap (`auto` sizes safely from model prices) | `auto` |
| `TOTAL_BUDGET_USD` | Cumulative budget ceiling across one server process | `5` (if set) |
| `RATE_LIMIT_MAX_WAIT_S` / `REQUEST_TIMEOUT_S` | Wait limit before falling back / overall call timeout (`s`) | `5` / `300` |
| `MAX_RETRIES` / `RETRY_MAX_DELAY_S` | Per-model exponential backoff retries (`Retry-After` honored) | `2` / `30` |
| `JUDGE_MODEL_ID` | Default external judge used by `eval` and `optimize` | `nemotron-super` |
| `AS_OF_DATE` | Evaluation date for `documents/manifest.yaml` precedence | today (`YYYY-MM-DD`) |
| `JINA_API_KEY` | Optional cross-encoder reranker before drafting | unset (off) |

---

## 6. Concurrency, Rate Limits & Cost Safety

Built in [src/compliance_agent/providers/](src/compliance_agent/providers) and [response_cache.py](src/compliance_agent/response_cache.py):

- **Atomic RPM + TPM rate limiting (`limiter.py`)**: A single per-model `asyncio.Lock` reserves both 1 request slot and estimated tokens inside a true 60-second sliding window, preventing parallel bursts from slipping past rate caps.
- **Pre-spend budget reservation (`meter.py`)**: Before any HTTP call leaves the process, `CostMeter` locks worst-case `(estimated_input + max_output)` USD against both the request cap and global `TOTAL_BUDGET_USD` — returning HTTP `402` cleanly before overspending, then settling actual token spend once the provider responds.
- **Smart retries & deadline failover (`router.py`)**: If rate-limit wait exceeds `RATE_LIMIT_MAX_WAIT_S`, traffic shifts straight to the next fallback; primaries with backups are capped at `<= 50%` of remaining request deadline so slow primaries don't starve fallbacks.
- **Single-flight deduplication (`response_cache.py`)**: Concurrent identical requests share one upstream run via SHA-256 key locking (`X-Cache: miss` vs `hit`).

---

## 7. Optimization, Benchmarks & Metrics

`eval/scenarios.jsonl` contains **31 scenarios** (`10` `plan`, `12` `not_allowed`, `9` `amended`, `5` `unsettled`, including `6` held-out cases excluded from `optimize`).

### Commands

```bash
# 1. Search cheapest model chain meeting quality >= 0.80 under a $5 budget
#    (can also run `optimize --eval ...` directly inside Docker or the venv)
uv run python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 2. Retrieval-only recall check (no LLM cost)
uv run python -m compliance_agent.cli eval --retrieval-only --label ret

# 3. Full external-judge evaluation -> writes reports/eval.csv
uv run python -m eval.run --label run --judge gpt-oss-120b

# 4. 25+ concurrent stress & cache benchmarks
uv run python -m compliance_agent.cli load-bench --concurrency 25 --primary nemotron-super --fallback nemotron-nano
uv run python -m compliance_agent.cli cache-bench --concurrency 25
```

### How Metrics Are Defined

- **`accuracy`**: Judge-verified `key_points` coverage + expected section/behavior checks (`not_allowed` vs `open_questions`) minus penalties for `must_not_include` / `must_not_rely_on` errors.
- **`hallucination_rate`**: `unsupported_final_claims / final_claims` — claims whose quote fails fuzzy matching or judge support verification.
- **`quality`**: `accuracy * (1 - hallucination_rate)` — compared against `--min-quality`.
- **`cost_per_answer_usd` & `p50` / `p95`**: Settled token spend from `CostMeter` (including retries/fallbacks) and end-to-end API latencies.

### Measured Results (`reports/optimize.csv` & `reports/eval.csv`)

`optimize` sorts usable candidates by blended token price, screens cheap configurations on `6` pilot scenarios, and confirms passing candidates on the `25` non-holdout scenarios (`qwen4-35b` cross-family judge):

| Run / Stage | Understand / Draft / Verify | Scenarios | Accuracy | Hallucination | Quality | Cost / Answer | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `optimize` pilot | `nano / nano / nano` | `6` | `0.0%` | `0.0%` | `0.000` | `$0.00000` | No |
| `optimize` pilot | `nano / super / nano` | `6` | `41.1%` | `0.0%` | `0.411` | `$0.00371` | No |
| `optimize` pilot | `nano / super / super` | `6` | `16.7%` | `6.2%` | `0.156` | `$0.00548` | No |
| `optimize` pilot | `super / super / nano` | `6` | `80.0%` | `1.0%` | `0.792` | `$0.00432` | Candidate |
| **`optimize` full** | **`super / super / nano`** | **`25`** | **`84.9%`** | **`0.7%`** | **`0.843`** | **`$0.00404`** | **Yes** |
| **Final `eval31` (`gpt-oss-120b` judge)** | **`super / super / nano`** | **`31`** | **`91.9%`** | **`2.6%`** | **`0.895`** | **`$0.00469`** | **Active (`config/selected.yaml`)** |

*(In the final 31-scenario run, key-point coverage was `92.7%`, unsupported final claims were `14/532`, total spend was `$0.1454`, and latencies were `54.8s` p50 / `116.9s` p95.)*

---

## 8. REST API & Standalone Python SDK

### Endpoints

| Method & Path | Purpose | Notes |
| --- | --- | --- |
| `GET /health` | Liveness check | Returns `{"status": "ok"}` |
| `GET /v1/models` | Config & readiness inspection | Lists configured models, `usable` key status, active step chains (zero secrets) |
| `POST /v1/plan` | Run compliance planner | Accepts `{"scenario": "...", "max_cost_usd": 0.05}`; returns `{plan, not_allowed, open_questions, usage}` + `X-Cache`, `X-Request-ID` |
| `GET/POST/DELETE /v1/history` | Web UI run archive | Stores saved workbench runs in SQLite (`data/history.db`) |

All errors return a uniform JSON envelope `{"error": {"type": "...", "message": "..."}}` (`422` `invalid_request`, `402` `budget_exceeded`, `429` `rate_limited`, `502` `upstream_error` / `upstream_rejected` / `model_output_invalid`, `503` `service_unavailable`, `504` `upstream_timeout`, `500` `internal_error`).

### Python Client Library (`./client`)

Zero dependency on server code — install standalone with typed Pydantic models, sync + async clients, `Retry-After`-aware backoff, and typed exceptions (`BudgetExceededError`, `RateLimitedError`, `UpstreamTimeoutError`, etc.):

```bash
pip install ./client
```

```python
from compliance_agent_client import AsyncComplianceAgentClient, ComplianceAgentClient, PlanRequest

with ComplianceAgentClient("http://localhost:8000") as client:
    res = client.plan(PlanRequest(scenario="A broker wants to let retail clients run Python algos via API.", max_cost_usd=0.05))
    for item in res.plan:
        print(item.step, [(c.document, c.page) for c in item.citations])
```

*(Also exposes `AsyncComplianceAgentClient` with identical `.health()` and `.plan(PlanRequest(...))` signatures.)*

---

## 9. Tests

```bash
docker compose run --rm planner pytest                             # full 200 backend & Doc 03 OCR tests in Docker
uv run pytest                                                    # local backend suites (install tesseract-ocr for Doc 03 OCR)
pip install ./client && pytest client/tests                      # 46 Python SDK unit & retry contract tests
(cd frontend && npm run lint && npm test && npm run build)       # oxlint, 8 Vitest checks, TypeScript + Vite bundle
```

---

## 10. Troubleshooting

- **OCR test fails locally (`test_pdf_03_ocr_patch_recovery`)**: Install `tesseract-ocr` on your OS, or run `docker compose run --rm planner pytest` where Tesseract is pre-installed.
- **Service starts (`GET /health` `200`) but `POST /v1/plan` returns `503 service_unavailable`**: No configured model has its API key set in `.env`; add at least one key and restart.
- **Frequent fallback to weaker models or `429 rate_limited`**: Increase `RATE_LIMIT_MAX_WAIT_S` (e.g. `60`) in `.env` so requests wait for primary capacity rather than switching early.
- **Swapped `config/models.yaml` entries**: Re-run `python -m optimize` so `config/selected.yaml` matches your registry (stale selections log a warning and fall back to default `models.yaml` chains automatically).
- **Docker container `502` / DNS failure on `127.0.0.53` or IPv6/NAT64 Linux hosts**: `docker-compose.yml` sets `build.network: host` for image builds; if runtime bridge containers cannot resolve external LLM API hosts on an IPv6-only/NAT64 Linux host, start the built container with host networking:
  ```bash
  docker build --network=host -t compliance-planner . && docker run --rm --network=host --env-file .env \
    -v ./config:/app/config -v ./reports:/app/reports compliance-planner
  ```
  *(or configure IPv6/DNS on your Docker daemon).*
