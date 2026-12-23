# RAG-Anything Backend

Python FastAPI backend that ingests documents, processes them with
[RAG-Anything](https://github.com/HKUDS/RAG-Anything) 1.4.4 (multimodal RAG over
LightRAG), stores extracted data, and exposes process/query/status endpoints.

## Storage backend

Selected via `RAG_STORAGE_BACKEND`:

- `file` (default) — LightRAG's default JSON/NanoVectorDB/NetworkX stores. Works
  today with no external services.
- `postgres` — KV/vector/graph/doc-status on PostgreSQL. Requires the `vector`
  (pgvector) and, for the graph store, Apache AGE extensions. See
  `scripts/enable_postgres.md`.
- **Hybrid** (in that runbook) — Postgres for KV/vector/doc-status but
  `graph_storage="NetworkXStorage"` on local disk, to avoid installing AGE.

Switching backends does **not** migrate existing data. Already-processed
documents skip multimodal content unless you call the `/reprocess` endpoint.
`working_dir` holds the parse cache and any file-backed stores, so keep it
durable even when using Postgres.

## Setup

The base interpreter is Python 3.13, but `lightrag-hku==1.4.9.9` pins
`numpy<2.0.0`, and numpy 1.26.4 has no 3.13 wheel (its source build needs
`Python.h`). So the venv is built on a standalone **Python 3.12** via `uv`
(3.12 has a numpy 1.26.4 wheel). No sudo, no system changes.

```bash
git clone <repo> && cd RAG-Anything
# obtain uv without ensurepip: seed a throwaway venv, pip-install uv, copy the binary
python3 -m venv --without-pip /tmp/uvenv
curl -fsS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
/tmp/uvenv/bin/python /tmp/get-pip.py
/tmp/uvenv/bin/python -m pip install --quiet uv && cp /tmp/uvenv/bin/uv /tmp/uvbin
# standalone CPython 3.12 + project venv
/tmp/uvbin python install 3.12
/tmp/uvbin venv --python 3.12 --seed .venv
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt` pulls `mineru[core]` (heavy: torch/opencv/transformers).
First **parse** downloads models — a runtime cost, not an install failure.

## Run

```bash
./run.sh                 # defaults to port 8000
PORT=8020 ./run.sh       # custom port
# or
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Uploads are limited by `MAX_UPLOAD_MB` (default 50) and an extension allowlist
(`ALLOWED_EXTENSIONS`); disallowed types return `415`, oversized `413`. Logs are
structured and scrub API keys/tokens/passwords. With
`RAG_STORAGE_BACKEND=postgres`, startup fails fast with an actionable message if
Postgres is unreachable or pgvector/AGE is missing.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + backend + parser status |
| POST | `/documents` | upload a document → `202 {doc_id}` |
| GET | `/documents/{doc_id}` | processing status |
| POST | `/documents/{doc_id}/reprocess` | force multimodal re-processing |
| POST | `/query` | query the indexed corpus |

## Configuration

Copy `.env.example` to `.env` and fill in credentials. `working_dir` (default
`./rag_storage`) is durable storage — keep it on a persistent volume.
