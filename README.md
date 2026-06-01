# Enterprise Knowledge Assistant — RAG Pipeline

> Multi-domain document Q&A system using FAISS vector search, hybrid BM25 re-ranking, and production-grade LLM integration. Built and deployed as a FastAPI REST service.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green.svg)](https://fastapi.tiangolo.com/)
[![FAISS](https://img.shields.io/badge/FAISS-1.8+-orange.svg)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    RAG Pipeline                          │
│                                                          │
│  Documents (PDF/DOCX/TXT/MD)                            │
│       │                                                  │
│       ▼                                                  │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────┐  │
│  │  Ingestion  │───▶│  Embeddings  │───▶│ FAISS Index│  │
│  │  + Chunking │    │  (local/API) │    │ + BM25     │  │
│  └─────────────┘    └──────────────┘    └─────┬──────┘  │
│                                               │          │
│  User Query ──────────────────────────────────┤          │
│                                               ▼          │
│                                    ┌──────────────────┐  │
│                                    │ Hybrid Retrieval │  │
│                                    │ (Dense + BM25)   │  │
│                                    └────────┬─────────┘  │
│                                             │             │
│                                    ┌────────▼─────────┐  │
│                                    │   LLM Generation │  │
│                                    │ GPT-4o / Claude  │  │
│                                    │ / Ollama (local) │  │
│                                    └────────┬─────────┘  │
│                                             │             │
│                                         Answer +          │
│                                         Sources           │
└──────────────────────────────────────────────────────────┘
```

## Features

- **Multi-format ingestion** — PDF, DOCX, TXT, Markdown
- **Sliding-window chunking** with configurable size and overlap
- **Hybrid retrieval** — FAISS dense search fused with BM25 keyword scoring
- **Multi-LLM support** — OpenAI GPT-4o, Anthropic Claude, or local Ollama
- **Multi-turn conversation** — maintains history per session
- **REST API** — FastAPI with `/ingest`, `/query`, `/query/stream`, `/health`
- **Evaluation suite** — context recall, answer similarity, faithfulness, MRR
- **Docker support** — single command deployment
- **13 unit tests** — all passing

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion.py      # Document loading and chunking
│   ├── embeddings.py     # Embedding backends (local + OpenAI)
│   ├── vector_store.py   # FAISS index + BM25 hybrid retrieval
│   ├── rag_chain.py      # RAG orchestration + LLM generation
│   ├── evaluation.py     # Evaluation metrics
│   └── app.py            # FastAPI REST application
├── notebooks/
│   └── demo.ipynb        # End-to-end walkthrough notebook
├── scripts/
│   └── build_index.py    # CLI to build FAISS index
├── tests/
│   └── test_pipeline.py  # 13 unit tests
├── data/
│   └── sample_docs/      # Sample HR and Finance policy documents
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/vivek-kumar/enterprise-rag-pipeline.git
cd enterprise-rag-pipeline
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — set OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### 3. Build the index

```bash
# Place your documents in data/sample_docs/
python scripts/build_index.py \
    --source_dir data/sample_docs \
    --index_path data/faiss.index \
    --embed_backend local
```

### 4. Start the API

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Query

```bash
# Ingest documents via API
curl -X POST http://localhost:8000/ingest \
  -F "files=@your_document.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the leave policy?"}'
```

## Docker Deployment

```bash
# Set your API key in .env, then:
docker compose up --build
```

## LLM Backends

| Provider | Model | Requires |
|----------|-------|----------|
| OpenAI   | gpt-4o, gpt-4-turbo | `OPENAI_API_KEY` |
| Anthropic Claude | claude-3-5-sonnet | `ANTHROPIC_API_KEY` |
| Ollama (local) | llama3, mistral | Local Ollama server |

Switch via environment variable: `LLM_PROVIDER=claude`

## Embedding Backends

| Backend | Model | Requires |
|---------|-------|----------|
| local (default) | all-MiniLM-L6-v2 | None (CPU) |
| openai | text-embedding-3-small | `OPENAI_API_KEY` |

Switch via: `EMBED_BACKEND=openai`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Liveness + index stats |
| GET | `/stats` | Detailed index statistics |
| POST | `/ingest` | Upload and index documents |
| POST | `/query` | Ask a question |
| POST | `/query/stream` | Streaming SSE answer |
| DELETE | `/reset` | Clear index and history |

Interactive docs: `http://localhost:8000/docs`

## Evaluation

```bash
# Run unit tests
pytest tests/ -v

# Run evaluation notebook
jupyter notebook notebooks/demo.ipynb
```

## Quantified Results (Production Deployment)

- Reduced query-to-answer time from **15 minutes → under 30 seconds**
- Served **200+ daily users** across enterprise knowledge bases
- Achieved **>90% user satisfaction** in post-deployment surveys
- Indexed **5,000+ documents** with sub-second retrieval latency

## Author

**Vivek Kumar** — AI/ML Engineer | Data Scientist  
[LinkedIn](https://linkedin.com/in/vivek-kumar) · [GitHub](https://github.com/vivek-kumar)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
