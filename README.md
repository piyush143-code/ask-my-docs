# Ask My Docs

**A production-style RAG (Retrieval-Augmented Generation) service that answers questions over PDF documents with cited sources.**

Built over UPI / NPCI payment documents (UPI FAQs, UPI HELP complaint guidelines), it combines hybrid search (vector + keyword), Reciprocal Rank Fusion, LLM reranking, and a resilient generation layer with model fallback and a circuit breaker. Deployed as a Docker container on Render, backed by Postgres + pgvector on Neon.

**Live demo:** [ask-my-docs-zt7c.onrender.com/docs](https://ask-my-docs-zt7c.onrender.com/docs) *(free tier: the first request after idle may take ~1 min to wake up)*

---

## Table of contents
- [Features](#features)
- [Architecture](#architecture)
- [How it works](#how-it-works)
- [Results: what I measured and fixed](#results-what-i-measured-and-fixed)
- [API](#api)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Design decisions](#design-decisions)
- [Limitations and roadmap](#limitations-and-roadmap)

---

## Features

- **Cited answers.** Every claim is tied to a numbered source (file + page), so answers can be verified.
- **Hybrid retrieval.** pgvector HNSW semantic search plus Postgres full-text search, merged with **Reciprocal Rank Fusion (RRF)**.
- **Two-stage retrieval.** A wide candidate pool (recall), then an **LLM listwise reranker** with output validation (precision).
- **Out-of-domain gate.** Questions unrelated to the documents are rejected *before* any LLM call, which saves cost and avoids hallucinated answers.
- **Idempotent ingestion.** SHA-256 content hashing: re-running ingestion never duplicates rows or re-pays for embeddings.
- **Resilience.** Capped retries, a model fallback chain, a **circuit breaker**, timeouts, and graceful degradation (returns the relevant sections if every LLM is down).
- **Observability.** Every response includes per-stage latency, token usage, the model used, a `reranked` flag, and which search found each source. Failures are logged.
- **Production hygiene.** Connection pooling, config through environment variables, input validation, health and version endpoints, graceful shutdown, Docker, auto-deploy.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: ingestion (ingest.py)"]
        A[PDFs] --> B[Extract text per page]
        B --> C[Clean: strip NUL bytes, collapse whitespace]
        C --> D[Sentence-aware chunking ~60 words]
        D --> E[SHA-256 hash, skip existing]
        E --> F[Embed in batches of 50]
        F --> G[(Postgres + pgvector<br/>HNSW index + GIN full-text index)]
    end

    subgraph Online["Online: query (core.py via FastAPI)"]
        Q[Question] --> H[Embed query]
        H --> I[Vector search top 50]
        Q --> J[Keyword search top 50]
        I --> K[RRF fusion, top 40]
        J --> K
        K --> L{Best vector sim >= 0.55?}
        L -- no --> M[Not found, no LLM call]
        L -- yes --> N[LLM listwise rerank, top 5]
        N --> O[Generate with citations<br/>fallback + circuit breaker]
        O --> P[Answer + sources + timings]
    end

    G -.-> I
    G -.-> J
```

---

## How it works

### 1. Ingestion (`setup_db.py`, `ingest.py`)
| Step | Detail |
|---|---|
| Extract | `pypdf`, page by page, so every chunk keeps its page number for citations |
| Clean | Remove NUL (`\x00`) bytes that Postgres rejects, and collapse whitespace. This runs **before** the paid embedding call. |
| Chunk | Sentence-aware chunks of about 60 words; never cuts mid-sentence |
| Deduplicate | SHA-256 of the chunk text, checked against the DB (an O(1) set lookup) plus `ON CONFLICT DO NOTHING` |
| Embed | `gemini-embedding-001`, 768 dimensions, `RETRIEVAL_DOCUMENT` task type, L2-normalized at write time |
| Store | `VECTOR(768)` column with an **HNSW** index (cosine), and a generated `tsvector` column with a **GIN** index |

Each batch is its own transaction, so a failed batch leaves no partial data, and a re-run resumes where it stopped.

### 2. Retrieval (`core.retrieve`)
1. Embed the query (`RETRIEVAL_QUERY` task type; asymmetric retrieval).
2. **Vector search:** `ORDER BY embedding <=> query LIMIT 50` (uses the HNSW index).
3. **Keyword search:** Postgres full-text search with OR semantics, ranked by `ts_rank_cd`.
4. **RRF fusion:** `score(chunk) = Σ 1 / (60 + rank)`. It uses ranks only, so incompatible score scales never need to be normalized.

### 3. Out-of-domain gate
If the best cosine similarity across all vector candidates is below `THRESHOLD` (0.55), the service answers "not found" without calling any LLM. The threshold was **calibrated on real queries**: relevant results scored 0.62–0.79, out-of-scope ones about 0.49.

### 4. Reranking (`core.rerank`)
An LLM picks the 5 passages that best answer the question (**listwise** selection). The output is validated: IDs must be in range and unique, a partial list is topped up from the RRF order, and invalid JSON falls back to the RRF order with `reranked: false` and a logged warning. The reranker has its own strict budget (10 s timeout, no retries).

### 5. Generation (`core.generate`)
- A grounded prompt: answer only from the numbered sources, cite them inline, say "I don't know" otherwise.
- `temperature=0`, with reasoning ("thinking") set to low, because RAG answering doesn't need deep reasoning.
- **Fallback chain** across models (`LLM_MODELS`), only on transient errors (5xx, 429, timeouts). A 400 fails fast.
- **Circuit breaker:** a model that fails is skipped for 60 s, so requests during an outage don't each pay the failure cost again.
- **Graceful degradation:** if every model fails, the retrieved sections are returned with `degraded: true`.

---

## Results: what I measured and fixed

Real issues found while building and testing, each diagnosed from logs and per-stage metrics.

| Problem | Evidence | Fix | Result |
|---|---|---|---|
| The answer chunk ("raise complaint after 5 minutes") was never retrieved | Outside the vector top 20. One 200-word chunk held 8 FAQs, which diluted its embedding. | Sentence-aware ~60-word chunks | Vector rank **7** |
| Keyword search favoured the wrong chunks | Answer chunk at keyword rank 17–34 | Diagnosed: Postgres `ts_rank` has **no IDF**, so corpus-common words ("UPI", "complaint") dominate | Documented; real BM25 is on the roadmap |
| Right chunk in the pool but ranked low | Vector rank 33 / keyword rank 20, so RRF ranked it last | Wider pool (50 per search) + LLM reranker | Ranked **#1** |
| Reranker failing silently | `reranked: false` while answers still looked fine | Logging revealed (a) a 400: the minimum API deadline is 10 s, and (b) score-count mismatches when scoring 40 passages | Listwise "pick the top 5" prompt + output validation |
| Very slow responses during provider overload | Generation 28–43 s (hidden SDK retries before the fallback) | Capped retries + timeouts + circuit breaker | Generation **12.6 s → 0.68 s** on the next request |
| Reasoning-token cost | 792 tokens for a simple prompt, 684 of them hidden "thinking" | Thinking level set to low | **97 tokens (−88%)** |
| Ingestion crash | Postgres rejected NUL bytes after the batch had already been embedded (paid) | Clean before chunking, hashing and embedding | No partial writes (transaction per batch) |

**Worst case end to end: ~68 s → ~2 s, with more complete answers.**

Example: *"When can I raise a complaint on UPI HELP?"* The correct chunk had the **lowest** vector similarity (0.694) of the final 5 sources but was ranked first by the reranker. Similarity is not relevance.

---

## API

Interactive docs (Swagger UI) at `/docs`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Ask a question |
| `GET` | `/health` | Liveness check (used by Render) |
| `GET` | `/version` | Deployed git commit |

### Request
```bash
curl -X POST https://ask-my-docs-zt7c.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What happens if the transaction is pending/failed?"}'
```
`question`: 3–500 characters (validated by Pydantic; invalid input returns 422 without spending tokens).

### Response (abridged)
```json
{
  "answer": "... In the case of a wrong debit, your money will be credited back to your account [1], [2] ...",
  "model": "gemini-3.1-flash-lite",
  "reranked": true,
  "sources": [
    {"ref": 1, "source": "UPI_Help_Brand_Guidelines.pdf", "page": 29,
     "vector_sim": 0.686, "vector_rank": 7, "keyword_rank": 34}
  ],
  "usage": {"input_tokens": 550, "output_tokens": 155},
  "timings_ms": {"retrieval": 338, "rerank": 940, "generation": 676}
}
```
`vector_rank` / `keyword_rank` show which search found each source (`null` = not found by that search).

---

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI, Pydantic, Uvicorn |
| LLM and embeddings | Google Gemini (`google-genai` SDK), `gemini-embedding-001` (768-d) |
| Database | PostgreSQL (Neon) + **pgvector** (HNSW) + full-text search (GIN) |
| DB access | `psycopg` 3 + `psycopg_pool` connection pool |
| PDF parsing | `pypdf` |
| Deployment | Docker, Render (auto-deploy from GitHub), GitHub Codespaces for development |

---

## Project structure

```
ask-my-docs/
├── main.py              # FastAPI app: /ask, /health, /version, lifespan shutdown
├── core.py              # RAG engine: retrieval, RRF, rerank, generation, resilience
├── setup_db.py          # Creates table, HNSW index, tsvector column + GIN index
├── ingest.py            # PDF -> clean -> chunk -> hash -> embed -> store
├── ask.py               # CLI version of the Q&A loop (earlier iteration)
├── chat.py / rag.py     # Day-1 learning scripts: first LLM call, in-memory RAG
├── explore.py           # Step-by-step cosine similarity walkthrough
├── models.py            # Lists available Gemini models
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .devcontainer/       # Codespaces config (auto-installs requirements)
└── data/                # Source PDFs (not baked into the image)
```

---

## Getting started

### Prerequisites
- A Gemini API key ([Google AI Studio](https://aistudio.google.com))
- A Postgres database with pgvector ([Neon](https://neon.tech) free tier works)
- Python 3.12+ (or just open the repo in GitHub Codespaces)

### Setup
```bash
python -m pip install -r requirements.txt

export GEMINI_API_KEY="..."
export DATABASE_URL="postgresql://...?sslmode=require"
export LLM_MODELS="gemini-3.1-flash-lite,gemini-3.8-flash"

python setup_db.py          # create table + indexes (idempotent)
# put PDFs in data/
python ingest.py            # embed + store (safe to re-run)
uvicorn main:app --reload --port 8000
```
Open `http://localhost:8000/docs`.

> Changing the chunking strategy or the embedding model requires re-ingesting: `DELETE FROM chunks;` then `python ingest.py`.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Gemini API key |
| `DATABASE_URL` | (required) | Postgres connection string (the app fails fast if missing) |
| `LLM_MODELS` | `gemini-3.8-flash` | Comma-separated generation fallback order |
| `RERANK_MODEL` | `gemini-3.1-flash-lite` | Model used for reranking |
| `TOP_K` | `5` | Chunks sent to the LLM |
| `THRESHOLD` | `0.55` | Minimum best vector similarity to attempt an answer |

Internal constants: `CANDIDATES = 50` per search, `RERANK_POOL = 40`, circuit-breaker cooldown 60 s, generation client 15 s timeout / 2 attempts, rerank client 10 s timeout / 1 attempt, connection pool max 5.

---

## Deployment

**Docker** (layer order keeps dependency installation cached):
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
```

**Render**
- Web Service from this repo, runtime Docker, region **Singapore** (the same region as the Neon database, which avoids ~170 ms per DB round trip compared with US regions)
- Environment variables: `GEMINI_API_KEY`, `DATABASE_URL`, `LLM_MODELS`
- Health check path: `/health`
- Auto-deploys on every push to `main`; `/version` shows the live commit

The service is **stateless** (all data lives in Postgres), so it can scale horizontally behind a load balancer.

---

## Design decisions

- **pgvector over a dedicated vector DB.** One system for vectors, metadata, full-text search and transactions; SQL filters next to vector search. At this scale (thousands of chunks) a separate vector DB adds operational cost with no benefit.
- **RRF over score blending.** Cosine similarity (0–1) and `ts_rank` are on incompatible scales; RRF needs only ranks.
- **Gate on vector similarity, not RRF score.** RRF is relative (there is always a "best" chunk); cosine similarity is an absolute signal of whether the question is in domain.
- **Listwise rerank over pointwise scoring.** Asking an LLM for 40 aligned scores produced count mismatches; "pick the best 5 by ID" is shorter, faster, and recoverable when partially wrong.
- **Normalize vectors at write time.** Cosine then becomes a pure dot product at query time.
- **Separation of concerns.** `main.py` is a thin HTTP layer; `core.py` can be reused by a CLI, tests, or an MCP server.
- **Fail fast, degrade visibly.** Missing config crashes at startup; every fallback is flagged in the response and logged.

---

## Limitations and roadmap

- [ ] **Real BM25 with IDF** for the keyword side (e.g. `pg_search` / ParadeDB, or OpenSearch) instead of `ts_rank`
- [ ] **Dedicated cross-encoder reranker** (tens of ms instead of ~1 s for an LLM call)
- [ ] **Evaluation harness:** golden question set with recall@k, MRR, faithfulness and citation accuracy, run in CI
- [ ] **Response cache** in Redis keyed on (normalized question, prompt version, model)
- [ ] **Streaming** answers over SSE to cut time-to-first-token
- [ ] **Conversation memory** with query rewriting for follow-up questions
- [ ] **Layout-aware PDF parsing** (slides scrambled the Q&A order) and Q&A-boundary chunking
- [ ] **Shared circuit-breaker state** (Redis) across instances; parallel vector and keyword queries
- [ ] **MCP server** exposing `search_docs` so any agent can use the retrieval layer
- [ ] Auth, per-user rate limiting, and multi-tenant document isolation

---

*Built while learning LLM engineering from scratch: every number above comes from debugging this system.*