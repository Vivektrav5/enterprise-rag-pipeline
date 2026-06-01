FROM python:3.11-slim

# ── System dependencies ────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ─────────────────────────────────────────
COPY src/       ./src/
COPY scripts/   ./scripts/
COPY data/      ./data/

# ── Environment defaults (override at runtime) ─────────────────
ENV EMBED_BACKEND=local \
    LLM_PROVIDER=openai \
    LLM_MODEL=gpt-4o \
    INDEX_PATH=data/faiss.index \
    TOP_K=5 \
    CHUNK_SIZE=512 \
    CHUNK_OVERLAP=64

EXPOSE 8000

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
