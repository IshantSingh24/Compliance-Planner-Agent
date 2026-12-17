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
| **Evaluated suite** | `32` scenarios (`10` plan, `13` not allowed, `9` amended, `5` unsettled; `7` holdouts incl. Doc-16 `s32`) |
| **Selected pipeline (`eval32`, judge `qwen4-35b`)** | **`84.3%`** accuracy (`0.837` quality), **`0.7%`** hallucination, **`0`** forbidden claims, **`$0.00375`**/answer (**78.2% cheaper** vs `$0.01719` uniform baseline), `46.2s` p50 |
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

![Low-Level Design](docs/images/lld.png)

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

**What you need on your machine:**
- **Docker Engine** + **Docker Compose v2** (`docker compose version`)
- Port **`8000`** available on localhost
- **At least one LLM API key** (`NVIDIA_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, or any OpenAI-compatible/Ollama key configured in [config/models.yaml](config/models.yaml); `docker-compose.yml` maps `host.docker.internal` automatically so local Ollama endpoints like `http://host.docker.internal:11434/v1` work from inside the container)

Everything else (Node Web UI build, Python `3.13`, `tesseract-ocr`, embedding cache, and SHA-256 index check) is built inside the container.

**1. Configure your API key(s):**

```bash
cp .env.example .env
# Edit .env and set at least one provider key (e.g., NVIDIA_API_KEY, GROQ_API_KEY, or your custom models.yaml key).
```

**2. Build and start the service:**

```bash
docker compose up --build        # foreground logs (use -d to run in background)
```

*(First cold build downloads Python/Node layers and the ~209 MB `BAAI/bge-base-en-v1.5` embedding cache once; subsequent builds reuse layers and finish in ~20s. `./config` and `./reports` are bind-mounted from the host, so editing `config/models.yaml` or reading `reports/` requires no image rebuild, while Web UI run history persists across restarts in the `history` Docker volume.)*

**3. Verify the container is healthy and see which models are active:**

```bash
curl http://localhost:8000/health      # -> {"status":"ok"}
curl http://localhost:8000/v1/models   # lists configured models, usable key status, and active step chains
```

**4. Use the product:**

- **Web UI Workbench:** Open **`http://localhost:8000/`** in your browser to run scenarios, view `Plan` / `Not Allowed` / `Open Questions` cards, inspect verbatim verified citations, check per-request token/USD cost, and revisit saved history.
- **REST API (`POST /v1/plan`):**

```bash
curl -X POST http://localhost:8000/v1/plan \
  -H "Content-Type: application/json" \
  -d '{"scenario": "A fintech app without SEBI registration wants to route orders via one shared broker API key.", "max_cost_usd": 0.05}'
```

- **Run CLI tasks inside Docker (`optimize`, `eval`, `ask`, `pytest`):**

```bash
# Ask a single question from CLI
docker compose run --rm planner python -m compliance_agent.cli ask \
  "A broker wants to let retail clients run Python algos via API." --show-sources

# Run model optimization / full evaluation (outputs write directly to host ./config and ./reports)
docker compose run --rm planner python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
docker compose run --rm planner python -m eval.run --label run

# Stop containers (`docker compose down -v` also clears saved UI history DB)
docker compose down
```

> **Note on host DNS & fast rebuilds:** The repo includes a Tesseract-complete [data/index/](data/index) (`chunks.jsonl`, `embeddings.npy`, `meta.json` — `~5.9 MB`). During startup/ingest, `store.py` checks `corpus_sha256`, `manifest_sha256`, and `ocr_engine`; if unchanged, ingest skips work in ~`3.5s` (`docker compose run --rm planner python -m compliance_agent.cli ingest --force` rebuilds from scratch). If running on a Linux host whose Docker bridge hits DNS errors (`127.0.0.53` / IPv6), run with `--network=host` as shown in [Troubleshooting](#10-troubleshooting).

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
│   ├── scenarios.jsonl          # 32 compliance evaluation scenarios with key points & citations
│   └── run.py                   # Entry point for `python -m eval.run`
├── examples/
│   ├── example_1_retail_api.json        # Verified full response for s01 (0 forbidden claims)
│   ├── example_2_blackbox_ra.json       # Verified full response for s02 (0 forbidden claims)
│   └── example_3_fintech_shared_key.json # Verified full response for s03 (0 forbidden claims)
├── reports/
│   ├── optimize.csv             # Every combination evaluated during model optimization
│   ├── eval.csv                 # Per-scenario metrics from `eval32-optimized`
│   └── load_test_25.json        # Real 25-concurrent-request benchmark summary & per-request rows
├── tests/                       # 206 backend, ingestion/OCR, gateway concurrency & contract tests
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
    # optional: timeout_s, max_tokens_param, sampling {temperature, top_p, seed}, extra_body
```

- **Plug in any single model & key cleanly:** Models whose `api_key_env` is unset are skipped at dispatch time. Active routing prefers [config/selected.yaml](config/selected.yaml), and whenever those entries have no API key set, [runtime.py](src/compliance_agent/runtime.py) automatically appends all usable keyed entries from your `config/models.yaml` as fallbacks — so dropping in a brand-new provider config with only one model & key works with zero HTTP `503` errors.
- **Newer OpenAI & thinking/reasoning models (GPT-5, o-series, Qwen/Nemotron reasoning):**
  - Set `max_tokens_param: max_completion_tokens` in `models.yaml` (if omitted, `transport.py` automatically detects HTTP 400 rejections for `max_tokens` or unsupported `sampling` keys such as `temperature`/`top_p`/`seed`, retries seamlessly with `max_completion_tokens`, and caches the adaptation per client).
  - Step 1 (`Understand`) reserves `DECOMPOSE_MAX_TOKENS=3072` so reasoning models have headroom for thinking tokens before emitting JSON.
  - Control reasoning/output behavior via `extra_body` without code edits (e.g., `extra_body: {reasoning_effort: low}` for OpenAI reasoning models, `{chat_template_kwargs: {enable_thinking: false}}` for NVIDIA NIM, or `{thinking: {type: disabled}}` for Anthropic).

### Environment Variables (`.env`)

See [.env.example](.env.example) for the full annotated list. Key knobs:

| Variable | Purpose | Default / Example |
| --- | --- | --- |
| `NVIDIA_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY` | Provider keys referenced by `api_key_env` | unset |
| `DEFAULT_MAX_COST_USD` / `PER_REQUEST_CAP_USD` | Per-request spend cap (`auto` sizes safely from model prices) | `auto` |
| `TOTAL_BUDGET_USD` | Cumulative budget ceiling across one server process | `5` (if set) |
| `RATE_LIMIT_MAX_WAIT_S` / `REQUEST_TIMEOUT_S` | Wait limit before falling back / overall call timeout (`s`) | `60` / `300` |
| `MAX_RETRIES` / `RETRY_MAX_DELAY_S` | Per-model exponential backoff retries (`Retry-After` honored) | `2` / `30` |
| `JUDGE_MODEL_ID` | External judge used by `eval` and `optimize` (auto-selects strongest usable model if unset) | auto |
| `AS_OF_DATE` | Evaluation date for `documents/manifest.yaml` precedence | today (`YYYY-MM-DD`) |
| `JINA_API_KEY` | Optional cross-encoder reranker before drafting | unset (off) |

---

## 6. Concurrency, Rate Limits & Cost Safety

Built in [src/compliance_agent/providers/](src/compliance_agent/providers) and [response_cache.py](src/compliance_agent/response_cache.py):

- **Atomic RPM + TPM rate limiting & per-call TPM guard (`limiter.py`, `router.py`)**: A single per-model `asyncio.Lock` reserves both 1 request slot and estimated tokens inside a true 60-second sliding window, preventing parallel bursts from slipping past rate caps. Any call whose `estimated_input + overhead + max_output` exceeds a model's `tokens_per_minute` limit raises `TokenLimitExceeded` and is never dispatched to that model (routing cleanly to higher-TPM fallbacks).
- **Pre-spend budget reservation (`meter.py`)**: Before any HTTP call leaves the process, `CostMeter` locks worst-case `(estimated_input + max_output)` USD against both the request cap and global `TOTAL_BUDGET_USD` — returning HTTP `402` cleanly before overspending, then settling actual token spend once the provider responds.
- **Smart retries & deadline failover (`router.py`)**: If rate-limit wait exceeds `RATE_LIMIT_MAX_WAIT_S`, traffic shifts straight to the next fallback; primaries with backups are capped at `<= 50%` of remaining request deadline so slow primaries don't starve fallbacks.
- **Single-flight deduplication (`response_cache.py`)**: Concurrent identical requests share one upstream run via SHA-256 key locking (`X-Cache: miss` vs `hit`).
- **Verified 25-concurrent-request run ([reports/load_test_25.json](reports/load_test_25.json))**: Real parallel burst against live endpoints completed **`25/25` requests (`0` failed, `$0.1018` total)**, cleanly diverting `49` rate-limited `nemotron-super` calls to fallback while enforcing `max_requests_in_any_60s == 15 == rpm_limit` (`rate_limits_respected: true`, `token_totals_match: true`, `cost_overruns: 0`).

---

## 7. Optimization, Benchmarks & Metrics

`eval/scenarios.jsonl` contains **32 scenarios** (`10` `plan`, `13` `not_allowed`, `9` `amended`, `5` `unsettled`, including `7` held-out cases excluded from `optimize` — among them [Doc-16 holdout `s32`](eval/scenarios.jsonl)).

### Commands

```bash
# 1. Search cheapest model chain meeting quality >= 0.80 under a $5 budget
#    (can also run `optimize --eval ...` directly inside Docker or the venv)
uv run python -m optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5

# 2. Retrieval-only recall check (no LLM cost)
uv run python -m compliance_agent.cli eval --retrieval-only --label ret

# 3. Full external-judge evaluation -> writes reports/eval.csv
uv run python -m eval.run --label run --judge qwen4-35b

# 4. 25+ concurrent stress & cache benchmarks
uv run python -m compliance_agent.cli load-bench --concurrency 25 --primary nemotron-super --fallback qwen4-35b nemotron-ultra --ids s01,s02,s03,s04,s05
uv run python -m compliance_agent.cli cache-bench --concurrency 25
```

### How Metrics Are Defined

- **`accuracy`**: `max(0.0, (covered - violated) / total_key_points)` — share of scenario `key_points` judged covered minus any `must_not_include` (`forbidden_stated`) penalties. (`not_allowed_detection_pct`, `open_question_detection_pct`, `citation_recall_pct`, and `stale_citations` on `must_not_rely_on` documents are tracked and reported separately.)
- **`hallucination_rate`**: `unsupported_final_claims / final_claims` — claims whose quote fails fuzzy matching or judge support verification (`keep_on_error=False`; any claim whose support check fails/times out is excluded from checked output).
- **`quality`**: `accuracy * (1 - hallucination_rate)` — compared against `--min-quality`.
- **`cost_per_answer_usd` & `p50` / `p95`**: Settled token spend from `CostMeter` (including retries/fallbacks) and end-to-end API latencies.

### Measured Results (`reports/optimize.csv`, `reports/eval.csv`, Before vs. After on Same Judge `qwen4-35b`)

`optimize` runs a judge preflight ping first (preventing wasted candidate spend if no judge key works), sorts usable candidates by blended token price, screens on `6` pilot scenarios, and confirms passing combinations on the `25` non-holdout scenarios under cross-family judge `qwen4-35b`:

| Run / Stage | Understand / Draft / Verify | Scenarios | Accuracy | Hallucination | Quality | Cost / Answer | Latency (p50 / p95) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `optimize` pilot | `nano / nano / nano` | `6` | `50.3%` | `4.2%` | `0.482` | `$0.00161` | `58.6s / 97.9s` | Failed `< 0.80` |
| `optimize` pilot | `nano / super / nano` | `6` | `91.1%` | `0.0%` | `0.911` | `$0.00426` | `29.6s / 100.1s` | Pilot pass |
| **`optimize` full** | **`nano / super / nano`** | **`25`** | **`88.5%`** | **`0.2%`** | **`0.882`** | **`$0.00416`** | **`60.8s / 93.1s`** | **Selected (`selected.yaml`)** |
| **Before (`eval32-baseline`, `qwen4-35b` judge)** | **`ultra / ultra / ultra`** | **`32`** | **`84.5%`** | **`0.5%`** | **`0.840`** | **`$0.01719`** | **`72.6s / 130.8s`** | Uniform flagship baseline (verified `draft` fallback) |
| **After (`eval32-optimized`, `qwen4-35b` judge)** | **`nano / super / nano`** | **`32`** | **`84.3%`** | **`0.7%`** | **`0.837`** | **`$0.00375`** | **`46.2s / 88.2s`** | **Final active pipeline (`0` forbidden, 78.2% cheaper)** |

*(Full per-scenario metrics sit in [reports/eval.csv](reports/eval.csv); holdout accuracy on `eval32-optimized` reached `81.2%` vs. `70.5%` on baseline, with `0` stale citations and `100%` not-allowed / open-question detection on both runs.)*

### Full Verified Answers to the 3 Example Scenarios

- [Example 1 — Broker Retail Python API (`s01`)](examples/example_1_retail_api.json) (`83.3%` accuracy, `0` forbidden claims, `0/27` unsupported claims)
- [Example 2 — Black-Box RA Strategy Across Brokers (`s02`)](examples/example_2_blackbox_ra.json) (`80.0%` accuracy, `0` forbidden claims, `0/27` unsupported claims)
- [Example 3 — Unregistered Fintech with Shared API Key (`s03`)](examples/example_3_fintech_shared_key.json) (`100.0%` accuracy, `0` forbidden claims, `0/22` unsupported claims)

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
docker compose run --rm planner pytest                             # full 206 backend & Doc 03 OCR tests in Docker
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
