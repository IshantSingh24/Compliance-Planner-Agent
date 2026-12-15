# Architecture Overview

Compliance Planner Agent processes Indian securities and algorithmic-trading compliance scenarios across four deterministic and LLM-backed stages over a curated SEBI/NSE corpus.

![Pipeline architecture](images/architecture.png)

## Diagrams (Excalidraw + Rendered Previews)

- **System Workflows** ([Excalidraw source](diagram/workflows.excalidraw)):
  ![System workflows](images/workflows.png)
- **Low-Level Design (LLD)** ([Excalidraw source](diagram/lld.excalidraw)):
  ![Low-level design](images/lld.png)

## 1. Ingestion and Precedence

- **Corpus manifest (`documents/manifest.yaml`)**: tracks issuance dates, `in_force` / `superseded` / `uncertain` states, `amended_by` scopes, `subordinate_to` relationships, and consolidated `reproduces` chains.
- **Extraction (`src/compliance_agent/ingest/`)**:
  - `pdf_reader.py`: extracts text and tables via PyMuPDF, removes colored strikethrough deletions (`redlines.py`), strips smaller-font lower-page footnote zones, and invokes Tesseract OCR (`ocr.py`) for image-embedded text.
  - `docx_reader.py`: extracts Word paragraphs and tables while preserving rendered and explicit page breaks.
  - `chunker.py`: segments pages at numbered/lettered regulatory clauses and formats large tables as header-preserving markdown blocks.
  - `embedder.py`: computes normalized `BAAI/bge-base-en-v1.5` passage vectors locally via FastEmbed.
- **Store (`src/compliance_agent/store.py`)**: builds `chunks.jsonl` and `embeddings.npy`, joins cross-page clauses with character-offset page maps, attaches active section headings and parent clause paths, and serves hybrid BM25 + cosine retrieval.

## 2. Four-Stage Execution Pipeline (`src/compliance_agent/agent.py`)

1. **Understand**: Generates 4–6 targeted search queries from the user scenario, guided by a live catalog of in-force documents and major sections. Bounded to 20% of the request deadline.
2. **Retrieve**: Runs hybrid BM25 + dense retrieval per query over in-force documents only, merges rankings via weighted reciprocal-rank fusion, optionally applies hosted cross-encoder reranking (`reranker.py`), and fills up to the 24,000-character source budget (`uncertain` documents ranked last).
3. **Draft**: Produces structured `plan`, `not_allowed`, and `open_questions` JSON citing source labels (`S1`, `S2`, ...) with verbatim quotes.
4. **Verify**:
   - Deterministic quote verification (`citations.py`) resolves source labels to exact `(document, page)` pairs and repairs mislabelled quotes when uniquely present.
   - Support verification checks that each quoted excerpt backs its claim.
   - Open-question resolution searches the store for each tentative question, rejects settled points whose passage explicitly names the subject, corrects registration/empanelment party mismatches against cited pages, and filters non-gap questions.

## 3. Model Routing, Limits, and Cost Accounting (`src/compliance_agent/providers/`)

- **Registry (`registry.py`)**: loads provider configs (`openai` and `anthropic` adapters), pricing, per-minute limits, timeouts, sampling options, and extra request payloads.
- **Rate Limiter (`limiter.py`)**: 60-second sliding-window admission for both request and token quotas simultaneously.
- **Cost Meter (`meter.py`)**: reserves worst-case USD spend before dispatch and settles actual token cost afterwards under an async lock.
- **Router (`router.py`)**: enforces retry backoff, fast rate-limit diversion when wait exceeds `RATE_LIMIT_MAX_WAIT_S`, and half-remaining-time caps on primary models with fallbacks.
