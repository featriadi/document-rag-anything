# Enabling the PostgreSQL storage backend

`RAG_STORAGE_BACKEND=postgres` moves LightRAG's KV, vector, graph and doc-status
stores onto PostgreSQL. The **vector** store needs the `vector` (pgvector)
extension; the **graph** store (`PGGraphStorage`) needs Apache **AGE**. Neither
extension is installed on this host, and adding them requires `sudo`.

If you cannot install AGE, use the hybrid layout (below) instead of the full
graph-on-Postgres path.

## 1. Install the extensions (needs superuser / sudo)

Package names vary by distro:

```bash
sudo apt install postgresql-17-pgvector      # provides `vector`
sudo apt install postgresql-17-age           # provides `age` (name varies)
```

Verify they are available to the server:

```bash
sudo -u postgres psql -tAc \
  "SELECT name FROM pg_available_extensions WHERE name IN ('vector','age');"
```

## 2. Create role and database

```sql
-- run as a superuser (e.g. `sudo -u postgres psql`)
CREATE ROLE rag LOGIN PASSWORD 'change-me';
CREATE DATABASE rag OWNER rag;
\c rag
CREATE EXTENSION IF NOT EXISTS vector;       -- required for PGVectorStorage
CREATE EXTENSION IF NOT EXISTS age CASCADE;  -- required for PGGraphStorage (skip if hybrid)
```

## 3. Point the app at it

In `.env` (see `.env.example`):

```
RAG_STORAGE_BACKEND=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_USER=rag
POSTGRES_PASSWORD=change-me
POSTGRES_DATABASE=rag
```

`RAGService.startup()` copies these into `os.environ` (the names LightRAG reads)
before constructing the graph. The graph store class names are
`PGKVStorage / PGVectorStorage / PGGraphStorage / PGDocStatusStorage`.

## 4. Verify

```bash
.venv/bin/python scripts/check_postgres.py
PG_DSN=postgresql://rag:change-me@localhost/rag .venv/bin/python -m pytest -q -m slow
```

## Hybrid layout (avoid Apache AGE)

To keep graph data on local disk (NetworkX) while KV/vector/doc-status live in
Postgres, override `graph_storage`:

```python
{"kv_storage": "PGKVStorage", "vector_storage": "PGVectorStorage",
 "graph_storage": "NetworkXStorage", "doc_status_storage": "PGDocStatusStorage"}
```

Graph entities/relations then persist under `working_dir/`, **not** in Postgres.

## Caveats

- **No automatic migration.** Switching `RAG_STORAGE_BACKEND` starts empty in the
  new backend; existing file-store data is not copied.
- **Multimodal re-processing.** Already-processed documents skip multimodal
  content on a fresh backend unless you call `POST /documents/{doc_id}/reprocess`
  (sets `force_multimodal_reprocess=True`).
- **Durable `working_dir`.** The parse cache and any file-backed stores live
  there — keep it on a persistent volume even with Postgres.
