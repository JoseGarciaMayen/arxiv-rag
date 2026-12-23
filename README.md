---
title: ArXiv RAG
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ArXiv RAG

<div align="center">

**Ask questions across multiple academic papers. Get grounded answers with source citations.**

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face-blue?style=flat-square)](https://josegm61-arxiv-rag.hf.space/)

![Stack](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square) ![Stack](https://img.shields.io/badge/FastAPI-0.100+-green?style=flat-square) ![Stack](https://img.shields.io/badge/pgvector-PostgreSQL-336791?style=flat-square) ![Stack](https://img.shields.io/badge/Groq%20%7C%20DeepSeek-configurable-orange?style=flat-square) ![Stack](https://img.shields.io/badge/React-TypeScript-61dafb?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

<a href="https://huggingface.co/spaces/josegm61/arxiv-rag">
  <img src="docs/demo.gif" alt="demo" />
</a>

</div>

---

## What it does

Instead of reading a 30-page paper to find a specific concept, you upload it and ask directly. The system retrieves the most relevant passages and generates a grounded answer citing which paper the information comes from.

- **Answers stream in token by token**, like ChatGPT or Gemini, so you start reading immediately instead of waiting for the full response to be generated.
- **It remembers the conversation**: follow-up questions like *"how do they apply that?"* reuse the previous messages as context, so you can have a real back-and-forth instead of one-shot questions.
- **You control what's in memory**: upload new PDFs and remove existing ones from the sidebar at any time. Every question is answered across all indexed documents simultaneously.

**Try it with a ready-made set of papers.** Download these foundational ML / information-retrieval papers into `docs/papers/`, then upload them through the UI to start asking questions. `wget -O <destination> <url>` saves each PDF under that name (no `wget`? use `curl -L -o <destination> <url>`, or install it with `sudo apt install wget` / `brew install wget`):

```bash
mkdir -p docs/papers
wget -O docs/papers/01_monobert_reranking_2019.pdf    https://arxiv.org/pdf/1901.04085
wget -O docs/papers/02_dpr_dense_retrieval_2020.pdf   https://arxiv.org/pdf/2004.04906
wget -O docs/papers/03_sentence_bert_2019.pdf         https://arxiv.org/pdf/1908.10084
wget -O docs/papers/04_text_ranking_survey_2021.pdf   https://arxiv.org/pdf/2010.06467
wget -O docs/papers/05_rag_original_2020.pdf          https://arxiv.org/pdf/2005.11401
wget -O docs/papers/06_ragas_2023.pdf                 https://arxiv.org/pdf/2309.15217
wget -O docs/papers/07_hnsw_ann_2016.pdf              https://arxiv.org/pdf/1603.09320
```

These are the same papers the retrieval pipeline itself is built on. See [Further reading](#further-reading) for what each one explains.

---

## Architecture

```
User Question 
      ↓
Query Rewriting (configured LLM provider)
      ↓
      ├─► Plain text ─────────► Okapi BM25 (k1=1.5, b=0.75) ─┐
      │                                                       ├─► RRF Fusion (top-20)
      └─► Embedding ──────────► Vector Search (pgvector)──────┘
                                                                      ↓
                                                          Cross-Encoder Reranking (top-5)
                                                                      ↓
                                                     Configured LLM provider → Answer
```

Most RAG systems stop at the embedding search step, convert the question to a vector, find similar chunks, send them to the LLM. This works reasonably well but has a key weakness: embedding models compress meaning into a fixed-size vector, which loses information. A question about "model training instability" might not match a chunk that discusses "gradient explosion" even though they're the same concept.

This system addresses that with a three-stage retrieval pipeline:

**1. Hybrid retrieval**

The question is searched two ways simultaneously:
- **Keyword search (Okapi BM25)**: tokenizes terms with standard saturation and length normalization (`k1=1.5`, `b=0.75`) to match exact terminology, model names, and author names. (Replaced PostgreSQL FTS `websearch_to_tsquery`, which scored MRR `0.04` on natural-language questions.)
- **Semantic search**: the question is converted to an embedding (a numerical representation of its meaning) and compared against all stored chunk embeddings. Great for conceptual matches even when the wording differs.

Neither approach is strictly better, they catch different things. Running both maximises recall.

**2. Reciprocal Rank Fusion (RRF)**

Each search returns its own ranked list of 20 candidates. RRF merges them by scoring each chunk as `Σ 1/(60 + rank)` across both lists. A chunk that ranks highly in both searches receives a much higher combined score than one that only appears in one. This surfaces the most consistently relevant results regardless of which retrieval method found them.

**3. Cross-encoder reranking**

The top-20 fused candidates are re-scored by a cross-encoder model (`ms-marco-MiniLM-L-6-v2`). Unlike the embedding model, which encodes the question and each chunk independently, the cross-encoder reads them together, letting it reason about how well a specific passage actually answers the specific question. This is slower but significantly more accurate, which is why it is only applied to the small set of candidates that survived the previous stages. The top-5 go to the LLM.

**Query rewriting**

Before retrieval runs, the user's question is rewritten using the conversation history. Follow-up questions like "how do they apply that?" are meaningless without context: the rewriter turns them into self-contained queries that work correctly in semantic search.

---

## Evaluation

Evaluated on a versioned 50-question pilot benchmark across 11 deduplicated papers (228 chunks; see [benchmark/README.md](benchmark/README.md) and [benchmark/DECISIONS.md](benchmark/DECISIONS.md) for protocol and caveats):

### Retrieval & Reranking (`2026-12-02-rerank-50q-pooled.json`)

| Method | MRR | nDCG@5 | Recall@5 | Latency p50 |
|---|---:|---:|---:|---:|
| PostgreSQL FTS (`ts_rank`, legacy) | 0.040 | 0.017 | 0.012 | 0.7 ms |
| Okapi BM25 | 0.874 | 0.766 | 0.796 | 2.7 ms |
| Dense (`all-MiniLM-L6-v2`) | 0.747 | 0.607 | 0.634 | 7.6 ms |
| Hybrid BM25 + Dense (RRF) | 0.859 | 0.730 | 0.739 | 12.0 ms |
| Dense + Cross-Encoder Rerank | 0.877 | 0.772 | 0.780 | 1024.4 ms |
| **Hybrid BM25 + Dense + Rerank (prod)** | **0.897** | **0.795** | **0.804** | 1198.4 ms |

### Answer Generation (`2026-12-01-generation-groq-vs-deepseek-50q.json`)

Measured with frozen top-5 retrieved contexts (`temperature=0.2`) and cross-provider LLM judging:

| Provider (`model`) | Context-supported (cross-judge) | Answers question | Cites context | Latency p50 | Errors |
|---|---:|---:|---:|---:|---:|
| **DeepSeek** (`deepseek-flash`) | **100.0%** (28/28) | **98.2%** | **96.0%** | **2.26 s** | **0/50** |
| **Groq** (`qwen/qwen3.8-27b`) | 90.9% (33/33) | 95.5% | 90.9% | 14.28 s | 17/50 (`RateLimitError`) |

*Note: Groq also hit 22/50 rate-limit failures when acting as cross-judge, so LLM-judge scores are pilot indicators rather than ground truth.*

```bash
# Run retrieval benchmark (requires local benchmark DB)
uv run python scripts/run_retrieval_benchmark.py --database-url postgresql://rag:rag@localhost:5432/arxiv --hypothesis "..." --rationale "..."

# Run RAGAS evaluation
uv run python -m app.evaluate
```

---

## Getting started

**Prerequisites:** Docker and Docker Compose.

```bash
git clone https://github.com/JoseGarciaMayen/arxiv-rag
cd arxiv-rag
./setup.sh
```

`setup.sh` asks which chat provider to use (`deepseek` recommended for reliability/latency, or `groq` as the free-tier default) and for the corresponding API credentials, then builds the images and starts everything. For DeepSeek, enter the exact model ID enabled for your API account; requests use the OpenAI-compatible API at `https://api.deepseek.com`.

You can also configure `.env` directly with `LLM_PROVIDER`, `GROQ_API_KEY` / `GROQ_MODEL`, or `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL`. `LLM_PROVIDER` selects the provider for query rewriting, answer generation, and the RAGAS evaluation judge.

| URL | What |
|---|---|
| http://localhost:3000 | App |
| http://localhost:8000/docs | Swagger UI (API reference) |

```bash
docker compose down   # stop
docker compose up     # start again (no rebuild)
```

---

## Deployment

The [live demo](https://huggingface.co/spaces/josegm61/arxiv-rag) runs on a **Hugging Face Space** (Docker SDK), with the database hosted on **Supabase** (managed PostgreSQL + pgvector).

A single container serves everything: the root `Dockerfile` builds the React frontend, serves it with nginx, and proxies `/api/` to an internal uvicorn process (see `deploy/hf/`). The image listens on port `7860` (set in the `README.md` front matter that the Space reads). The `docker-compose` setup keeps using `Dockerfile.api` for local, multi-container development.

To deploy your own:

1. Create a **Docker Space** on Hugging Face and add `DATABASE_URL`, `LLM_PROVIDER`, and the selected provider's API key/model variables as **Secrets/Variables**.
2. For the database, create a Supabase project and use its **Session pooler** connection string (works over IPv4, which the direct connection does not). The schema and indexes are created automatically on startup.
3. Push this repo to the Space's git remote. The build runs and the demo is live.

On the free tiers the Space sleeps after inactivity and Supabase pauses after a week, so an external scheduled keep-alive ping wakes the demo every few hours.

### Operations & Observability

**Environment variables / secrets**

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `DATABASE_URL` | Yes | — | PostgreSQL/pgvector connection string (stored as a secret in cloud deployments) |
| `LLM_PROVIDER` | No | `groq` | Active chat/judge provider (`groq` or `deepseek`) |
| `GROQ_API_KEY` / `GROQ_MODEL` | When `groq` | `qwen/qwen3.8-27b` | Groq API secret and model ID |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | When `deepseek` | — | DeepSeek API secret and exact account-enabled model ID |
| `MAX_UPLOAD_BYTES` | No | `52428800` | Streaming upload limit in bytes (50 MB) |
| `LOG_LEVEL` | No | `INFO` | Structured JSON log level |

**Probes, metrics, and logs**

- `GET /health` returns liveness status (`{"status": "ok", "model": "all-MiniLM-L6-v2"}`).
- `GET /ready` executes `SELECT 1` against PostgreSQL and returns `200` with active provider or `503` without exposing connection details.
- `GET /metrics` returns in-memory operational counters (uptime, total/4xx/5xx requests, p50/p95 latency globally and per normalized route template). Polling `/metrics` does not increment request counts.
- Every request emits a single-line JSON log with `timestamp`, `level`, `request_id`, `method`, `path`, `status_code`, and `latency_ms` (and echoes/sanitizes `X-Request-ID`). Request bodies and secrets are never logged.

**Smoke check & teardown**

```bash
# Smoke check (local API)
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
curl -fsS http://localhost:8000/metrics

# Local teardown (add -v to remove the pgdata volume)
docker compose down -v
```

To tear down the cloud demo, pause or delete the Supabase project and pause or remove the Hugging Face Space from their respective dashboards.

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload and index a PDF |
| `POST` | `/query` | Ask a question (supports conversation history) |
| `POST` | `/query/stream` | Same as `/query`, but streams the answer token by token (SSE) |
| `GET` | `/documents` | List indexed documents with chunk counts |
| `DELETE` | `/document/{filename}` | Remove a document and its embeddings |
| `GET` | `/health` | Liveness check |
| `GET` | `/ready` | Readiness check (verifies PostgreSQL connectivity) |
| `GET` | `/metrics` | Operational counters and p50/p95 latency by route |

---

## Stack

| Component | Choice | Why |
|---|---|---|
| Vector store | pgvector | FAISS doesn't persist between restarts and doesn't scale to multiple users. Pinecone is a paid external service. pgvector runs inside PostgreSQL, which is already needed for metadata: no extra infrastructure, and the query/hybrid search stays in one place |
| Embeddings | all-MiniLM-L6-v2 | Free, runs fully local, 384 dims sufficient for academic text. `allenai-specter` would be more domain-specific but requires significantly more resources |
| Reranker | ms-marco-MiniLM-L-6-v2 | Cross-encoder trained on MS MARCO passage ranking, runs locally, meaningfully improves relevance over cosine similarity alone |
| LLM | Groq + qwen/qwen3.8-27b | Default provider/model (configurable via `LLM_PROVIDER` / `GROQ_MODEL` / `DEEPSEEK_MODEL`). The prompt is decoupled from the model: easy to swap |
| PDF parsing | PyMuPDF | More reliable than pypdf for academic papers with columns, figures, and tables; pypdf was previously used and it fails on some complex layouts |
| Backend | FastAPI | Async, typed, auto-generates Swagger UI at `/docs` |
| Frontend | React + Vite + TypeScript + Tailwind | Served via nginx in Docker: nginx also proxies `/api/*` to FastAPI since the browser can't reach the internal Docker network directly |

---

## Known limitations

- Metadata chunks (acknowledgements, copyright notices) occasionally pass the quality filters and appear in retrieval results
- No authentication on the API: anyone who can reach the server can upload documents or query

---

## Further reading

The retrieval pipeline is built on a handful of foundational papers. Each row links to the paper and maps it to the part of the system it explains:

| Paper | Explains |
|---|---|
| [Reciprocal Rank Fusion](https://dl.acm.org/doi/10.1145/1571941.1572114) (Cormack et al., 2009) | How dense + keyword results are fused (`reciprocal_rank_fusion`) |
| [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085) (Nogueira & Cho, 2019) | The cross-encoder reranking stage |
| [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) (Karpukhin et al., 2020) | Semantic search and why it complements BM25 |
| [Sentence-BERT](https://arxiv.org/abs/1908.10084) (Reimers & Gurevych, 2019) | The `all-MiniLM-L6-v2` embedding model |
| [Text Ranking: BERT and Beyond](https://arxiv.org/abs/2010.06467) (Lin et al., 2021) | Survey tying the whole retrieval stack together |
| [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020) | The original RAG pattern |
| [RAGAS](https://arxiv.org/abs/2309.15217) (Es et al., 2023) | The evaluation metrics in `app/evaluate.py` |
| [HNSW](https://arxiv.org/abs/1603.09320) (Malkov & Yashunin, 2016) | The approximate nearest-neighbour index on embeddings |

These are the same PDFs downloaded by the [`wget` commands in **What it does**](#what-it-does), so once you've run those, you already have them locally both as test documents for the app and as reading material.

RRF (Cormack 2009) is behind the ACM paywall, so it has no free PDF link. The
DOI above points to it. BM25 is best read in *Introduction to Information
Retrieval* (Manning et al., free online), chapter on ranked retrieval.

---

## Project structure

```
arxiv-rag/
├── app/
│   ├── api.py                   # FastAPI endpoints, lifespan, observability middleware
│   ├── evaluate.py              # RAGAS evaluation
│   ├── generation_benchmark.py  # Generation comparison helpers
│   ├── ingest.py                # PDF extraction, chunking, embedding, atomic pgvector storage
│   ├── llm_client.py            # Provider abstraction (Groq / DeepSeek)
│   ├── models.py                # Shared model instances (embedder + reranker)
│   ├── observability.py         # Structured JSON logging, X-Request-ID, metrics registry
│   ├── query.py                 # Hybrid search (BM25 + dense), RRF, reranking, LLM generation
│   ├── retrieval_benchmark.py   # BM25 index, RRF, rerank, and evaluation helpers
│   └── retrieval_metrics.py     # Recall@k, MRR, nDCG@k
├── benchmark/                   # Versioned corpus, queries, pooling judgments, experiments
├── deploy/hf/                   # nginx and entrypoint config for Hugging Face Spaces
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── ChatWindow.tsx
│   │   ├── hooks/
│   │   │   └── useChat.ts
│   │   ├── App.tsx
│   │   └── types.ts
│   ├── nginx.conf
│   ├── Dockerfile
│   └── package.json
├── scripts/
│   ├── build_retrieval_corpus.py
│   ├── load_retrieval_benchmark_corpus.py
│   ├── review_pooling.py
│   ├── run_generation_benchmark.py
│   └── run_retrieval_benchmark.py
├── docs/
│   └── demo.gif
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_benchmark_dataset.py
│   ├── test_generation_benchmark.py
│   ├── test_ingest.py
│   ├── test_integration_db.py
│   ├── test_llm_client.py
│   ├── test_observability.py
│   ├── test_query.py
│   ├── test_retrieval_benchmark.py
│   └── test_retrieval_metrics.py
├── .github/workflows/ci.yml
├── setup.sh
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.api
└── pyproject.toml
```
