# Blueprint: RAG-Anything Document Processing Backend

> Generated: 2026-12-23 · Revised after adversarial review (all findings verified against PyPI + upstream source).
> Target: `/home/james/Projects/testing/RAG-Anything` (non-git; contains only `plans/`)
> Objective: Python FastAPI backend that ingests documents, processes them with **RAG-Anything 1.4.4** (multimodal RAG over LightRAG), stores the extracted data, and exposes process/query/status endpoints. Storage backend selectable: **file** (default, works today) vs **postgres** (production, documented runbook).

---

## Pre-flight Findings (verified on this host)

| Fact | Value | Impact |
|---|---|---|
| Python | 3.13.5 | ⚠️ base interpreter, but see numpy row — build venv on 3.12 |
| **numpy on 3.13** | ❌ **blocker**: `lightrag-hku==1.4.9.9` pins `numpy<2.0.0`; numpy 1.26.4 has **no cp313 wheel**, source build fails (`Python.h` absent, `python3.13-dev` needs sudo) | **build venv on standalone CPython 3.12** via `uv` (3.12 has a numpy 1.26.4 wheel); no sudo, pins unchanged |
| `uv` | ❌ absent system-wide | pip-install `uv` into the seed venv, copy the binary out to run it |
| **`python3 -m venv`** | ❌ **fails**: `ensurepip` missing, `python3.13-venv` not installed, sudo needs password | **`uv venv --python 3.12 --seed`** (does not need `ensurepip` / get-pip) |
| **GPU / torch wheels** | ❌ **no GPU**; default `torch` pulls 15–22 `nvidia_*` wheels (~400 MB each), download fails on flaky link | **pre-install CPU torch** (`torch==2.9.1+cpu` from `download.pytorch.org/whl/cpu`, see `constraints.txt`) before requirements |
| Docker | ❌ absent | no containers; run Postgres natively |
| LibreOffice (`soffice`) | ✅ `/usr/bin/soffice` | Office docs parsed |
| PostgreSQL 17 | ✅ running `:5432`, but **peer-auth**, no passwordless role, sudo blocked | cannot create role/db non-interactively |
| pgvector | ❌ not installed | `PGVectorStorage` unavailable until installed |
| Apache AGE | ❌ not installed | `PGGraphStorage` (the only PG graph option in 1.4.x) unavailable |
| `gh` CLI | ✅ authed `aditya_c2s` | PR workflow possible after `git init` |
| Target dir | non-git; contains only `plans/` | Step 1 inits git, leaves `plans/` untouched |

### Locked dependency facts (the review's Critical #1)
- `raganything==1.4.4` declares **`lightrag-hku<1.5`** and **`mineru[core]>=3.4.1,<4`** (hard dep, pulls torch/opencv/transformers — multi-GB, downloads models on first parse). MinerU is **mandatory**, not optional.
- Therefore pin **`lightrag-hku==1.4.9.9`** (latest 1.4.x). `lightrag-hku==1.5.8` is **unsatisfiable** with raganything 1.4.4.
- In 1.4.9.9 the Postgres store class names are **`PGKVStorage`, `PGVectorStorage`, `PGGraphStorage`, `PGDocStatusStorage`**. `PGTableGraphStorage` and `config_storage_anchor.json` are **1.5-only** — do not reference them.
- **`PGGraphStorage` requires the Apache AGE extension** (SQL `CREATE EXTENSION age`). It degrades *only at init*: the extension-setup call catches the error and warns instead of raising, so the app still boots — but any graph read/write then fails at runtime without AGE. So a full-Postgres deployment needs **both pgvector AND AGE**. Pragmatic alternative documented in Step 6: keep graph on `NetworkXStorage` (file) and put only KV/vector/doc_status on Postgres — avoids AGE entirely.
- **`process_document_complete()` returns `None`** and accepts `doc_id`. Generate the `doc_id` yourself; read status back via `lightrag.doc_status.get_by_id(doc_id)`.

---

## Architecture Overview

```
HTTP → FastAPI (app/main.py)  ── lifespan: service.startup()/shutdown()
        ├── GET  /health                 liveness + backend + parser_ok
        ├── POST /documents              upload (sanitized) → asyncio task → 202 {doc_id}
        ├── GET  /documents/{doc_id}     status via lightrag.doc_status.get_by_id
        ├── POST /documents/{id}/reprocess  force_multimodal_reprocess=True
        └── POST /query                  aquery / aquery_with_multimodal
   ↓
RAGService (app/service.py)  — single shared instance + asyncio.Lock (serialize inserts)
   ↓
Settings (app/config.py)  — env-driven; build_lightrag_kwargs() maps backend→4 class names
   ↓
RAGAnything / LightRAG  — four stores: KV, vector, graph, doc_status
```

**Concurrency (Critical #6):** In lightrag 1.4.9.9 + raganything 1.4.4 the pipeline does **not** raise on a busy insert: `ainsert` enqueues the document and returns, and RAGAnything's `_wait_for_text_processing` (processor.py) polls the pipeline status and re-runs the pipeline itself if a run ends without reaching the doc. `RAGService.process` still holds an `asyncio.Lock`, but as a **deliberate design choice** — serialize the heavy MinerU parse and avoid duplicate `doc_status` writes — not because the framework requires it. Run processing in a background asyncio task (not a thread pool over the same loop), so the event loop stays responsive.

**Backend switch (was a contradiction):** with lightrag 1.4.9.9 there is **no anchor file**, so switching `RAG_STORAGE_BACKEND` is genuinely close to one env var — but switching does **not** migrate existing data, and multimodal content is skipped for already-processed docs unless `force_multimodal_reprocess=True`. The `/reprocess` endpoint covers that.

---

## Step Graph

```
S1 scaffold+venv ─► S2 config ─► S3 service ─► S4 API ─► S5 tests ─► S6 storage(pg) ─► S7 hardening
                                          └──────────────► S6
```
- **Parallelizable:** none (empty repo, linear skeleton). S5 after S4. S7 after S4 (after S6 is fine too).
- **Model tier:** S1–S5, S7 default; **S6 strongest** (storage correctness) — but note S6 is only *partially executable on this host* (see S6).

---

## Step 1 — Scaffold, venv (with workaround), deps, git init

**Model tier:** default · **Depends on:** none · **Rollback:** wipe everything except `plans/`

### Context brief
Dir contains only `plans/`, no git, `python3 -m venv` broken here, and the base Python 3.13 cannot satisfy `numpy<2.0.0` (no cp313 wheel). Build the venv on a standalone **CPython 3.12** via `uv`. Install the pinned pair + test deps. MinerU (heavy) comes in automatically as a raganything dependency; first **parse** downloads models — that's a runtime cost, not an install failure.

### Tasks
1. `git init` (`git branch -m main`).
2. Layout: `app/{__init__,main,config,service,schemas,logging}.py`, `tests/{__init__,conftest}.py`, `scripts/`, `requirements.txt`, `.env.example`, `.gitignore`, `README.md`.
3. **Create venv on 3.12 (workaround, verified on this host):**
   ```bash
   cd /home/james/Projects/testing/RAG-Anything
   # get uv: seed a throwaway 3.13 venv, pip-install uv, copy the binary out
   python3 -m venv --without-pip /tmp/uvenv
   curl -fsS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
   /tmp/uvenv/bin/python /tmp/get-pip.py
   /tmp/uvenv/bin/python -m pip install --quiet uv && cp /tmp/uvenv/bin/uv /tmp/uvbin
   # install standalone CPython 3.12 (no sudo) and build the project venv on it
   /tmp/uvbin python install 3.12
   /tmp/uvbin venv --python 3.12 --seed .venv
   .venv/bin/python --version          # expect 3.12.x
   ```
4. `requirements.txt`:
   ```
   raganything==1.4.4
   lightrag-hku==1.4.9.9          # NOT 1.5.x — raganything 1.4.4 requires <1.5
   fastapi>=0.115
   uvicorn[standard]>=0.32
   python-multipart>=0.0.9
   pydantic>=2.7
   pydantic-settings>=2.4
   python-dotenv>=1.0
   # tests (Critical #3 — were missing):
   pytest>=8.4
   pytest-asyncio>=1.2
   httpx>=0.27
   # postgres path only (match lightrag 1.4.9.9 offline-storage extra):
   asyncpg>=0.31.0
   pgvector>=0.4.2
   ```
5. `.gitignore`: `.venv/ __pycache__/ .env rag_storage/ inputs/ output/ *.log`.
6. **Pre-install CPU-only torch** (this host has no GPU — otherwise `torch` pulls ~15 CUDA wheels and the download fails):
   ```bash
   .venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu" torchvision
   .venv/bin/pip install -r requirements.txt    # torch already satisfied → no nvidia_* wheels
   ```
   `constraints.txt` pins `torch==2.9.1+cpu` / `torchvision` for reproducibility. `requirements.txt` install may pull `mineru[core]`; opencv needs `libgl1 libglib2.0-0` at *runtime* (import-time may warn) — those need sudo, so if blocked note in README and proceed; mocked tests don't touch opencv.

### Verification
```bash
source .venv/bin/activate
.venv/bin/python --version                  # expect 3.12.x
pip install -r requirements.txt
python -c "import raganything, lightrag, fastapi; print('ok')"
python -c "from raganything import RAGAnything, RAGAnythingConfig; print('raganything ok')"
pip show lightrag-hku | grep -i version     # expect 1.4.9.9
python -c "import numpy; print(numpy.__version__)"   # expect 1.26.4
git status
```

### Exit criteria
- [ ] venv built on Python 3.12 (`uv`-managed); all imports OK; `lightrag-hku==1.4.9.9`, `numpy==1.26.4`
- [ ] `rag_storage/`, `.venv/` ignored
- [ ] commit `chore: scaffold backend project`

**Mutation fallback:** if MinerU cannot import (missing libGL and no sudo), do **not** block — proceed to build code paths; document that live parsing is deferred. Code and mocked tests still work.

---

## Step 2 — Configuration layer

**Model tier:** default · **Depends on:** S1 · **Rollback:** revert config.py+.env.example

### Context brief
One pydantic-settings `Settings` = single source of truth. The storage seam lives here: `lightrag_kwargs()` maps `RAG_STORAGE_BACKEND` → storage class names for lightrag 1.4.9.9.

### Tasks
1. `app/config.py`:
   - `Settings(BaseSettings)`, `SettingsConfigDict(env_file=".env", extra="ignore")`.
   - Fields: `working_dir="./rag_storage"`, `parser="mineru"`, `parse_method="auto"`, `enable_image/table/equation_processing=True`, `rag_storage_backend: Literal["file","postgres"]="file"`.
   - LLM `llm_model/llm_base_url/llm_api_key`; VLM `vlm_model/vlm_base_url/vlm_api_key`; Embedding `embedding_model/embedding_dim=3072/embedding_base_url/embedding_api_key`.
   - Postgres (only when backend=postgres): `postgres_host/port/user/password/database`.
   - `lightrag_kwargs() -> dict`:
     - file → `{}` (LightRAG defaults: JsonKVStorage, NanoVectorDBStorage, NetworkXStorage, JsonDocStatusStorage)
     - postgres → `{"kv_storage":"PGKVStorage","vector_storage":"PGVectorStorage","graph_storage":"PGGraphStorage","doc_status_storage":"PGDocStatusStorage"}`   ← **PGGraphStorage, not PGTableGraphStorage**
   - `postgres_env() -> dict` → `{"POSTGRES_HOST","POSTGRES_PORT","POSTGRES_USER","POSTGRES_PASSWORD","POSTGRES_DATABASE"}` for os.environ injection pre-init.
   - `@lru_cache get_settings()`.
2. `tests/test_config.py`: file→`{}`; postgres→4 correct class names; env override works (`monkeypatch.setenv("RAG_STORAGE_BACKEND","postgres")`).

### Verification
```bash
pytest tests/test_config.py -q
python -c "from app.config import get_settings;print(get_settings().lightrag_kwargs())"
```

### Exit criteria
- [ ] file→empty, postgres→4 PG classes (names exactly as above), tests pass

---

## Step 3 — RAGService (init + process + query)

**Model tier:** default · **Depends on:** S2 · **Rollback:** revert service.py

### Context brief
Wrap RAGAnything with async lifecycle + a **serialization lock**. Use the real entrypoint **`_ensure_lightrag_initialized()`** (exists in v1.4.4). `process_document_complete` returns None — you pass and keep your own `doc_id`, then read `lightrag.doc_status.get_by_id(doc_id)`. Copy LLM/VLM/embedding wiring from the README (`openai_complete_if_cache`, `openai_embed`, `EmbeddingFunc`, `image_mime_type`).

### Tasks
1. `app/service.py`:
   - `class RAGService`:
     - `self._lock = asyncio.Lock()`
     - `async startup()`: if backend=postgres → `os.environ.update(settings.postgres_env())` first; construct `RAGAnything(config=..., llm_model_func=, vision_model_func=, embedding_func=, lightrag_kwargs=settings.lightrag_kwargs())`.
     - `async shutdown()`: `await rag.finalize_storages()`.
     - `async process(file_path, doc_id)`: `async with self._lock:` → `await rag.process_document_complete(file_path, doc_id=doc_id, force_multimodal_reprocess=force)`; then return `doc_id` (do NOT rely on a return value).
     - `async status(doc_id)`: `await self.rag.lightrag.doc_status.get_by_id(doc_id)`.
     - `async query(text, mode, multimodal=None)`: `aquery` or `aquery_with_multimodal`.
     - `health()`: `{backend, parser_ok: rag.check_parser_installation(), ...}` guarded in try/except.
   - Model funcs: exact README patterns (vision handles `messages` and `image_data` branches; embedding `EmbeddingFunc(embedding_dim=3072, max_token_size=8192, func=partial(openai_embed.func,...))`). Import paths: `openai_complete_if_cache`/`openai_embed` from `lightrag.llm.openai`, `EmbeddingFunc` from `lightrag.utils`, `image_mime_type` from `raganything.image_signature` — not from `raganything` top level.
2. `scripts/smoke_process.py` — manual, guarded by `SMOKE=1`, real creds.
3. `tests/test_service.py`: build service with **mocked** LLM/VLM/embedding (echo string, fixed-dim vectors); assert constructs, lock serializes (two concurrent `process` calls don't overlap), `status()` calls into doc_status. No network.

### Verification
```bash
pytest tests/test_service.py -q          # mocked, offline
SMOKE=1 python scripts/smoke_process.py  # manual, needs creds + sample pdf
```

### Exit criteria
- [ ] builds offline with mocks; `health()` works; lock enforces serialization
- [ ] `process` returns the caller's `doc_id`; `status` reads doc_status

---

## Step 4 — FastAPI app + endpoints

**Model tier:** default · **Depends on:** S3 · **Rollback:** revert main.py/schemas.py

### Context brief
Lifespan owns startup/shutdown. Uploads saved with a **sanitized** filename, processed in a background asyncio task (the service lock handles serialization). Status reads LightRAG doc_status.

### Tasks
1. `app/schemas.py`: `QueryRequest{query, mode="hybrid", multimodal?}`, `QueryResponse`, `DocumentAccepted{doc_id,status}`, `DocumentStatus`, `HealthResponse`.
2. `app/main.py`:
   - `lifespan`: `startup()` … `shutdown()`.
   - `GET /health` → service.health().
   - `POST /documents`: multipart; `safe = Path(file.filename).name` (Critical #14 — strip path separators); enforce size limit; save to `inputs/<uuid>_<safe>`; `doc_id = uuid4().hex`; `asyncio.create_task(service.process(path, doc_id))`; return 202.
   - `GET /documents/{doc_id}` → 404 if `status()` None; else shape it.
   - `POST /documents/{doc_id}/reprocess` → task with `force_multimodal_reprocess=True`.
   - `POST /query` → service.query.
   - Exception handler → 500 generic, no secrets (Critical: secrets handling).
3. `tests/test_api.py`: `TestClient` with `RAGService` dependency overridden by a mock; assert 202+doc_id, status shape, 404 path, query passthrough, health.

### Verification
```bash
pytest tests/test_api.py -q
uvicorn app.main:app --port 8000 &   # manual
curl -s localhost:8000/health
```

### Exit criteria
- [ ] 202 upload, status 200/404, query answer, health; filename sanitized
- [ ] API tests green with mocked service; no secrets leak

---

## Step 5 — Offline integration test

**Model tier:** default · **Depends on:** S4 · **Rollback:** delete fixtures

### Context brief
Prove ingest→query **without network and without heavyweight parsing** by using **`insert_content_list([{"type":"text","text":...}])`** (Critical #9/#10 — avoids ReportLab `.txt` path and avoids needing to parse a real file). It still calls `_ensure_lightrag_initialized()`; since MinerU is installed (S1), `check_parser_installation()` passes and no model download occurs for pure-text content-list insert.

### Tasks
1. `tests/conftest.py`: `RAGService` with mock funcs, file backend, `tmp_path` working_dir.
2. `tests/test_integration.py`: `insert_content_list` a text doc → `query` → assert non-empty answer; assert `doc_status.get_by_id` shows the doc. Mark `@pytest.mark.slow` only if it ends up network-needing (it shouldn't).

### Verification
```bash
pytest -q            # fast suite, offline
```

### Exit criteria
- [ ] offline ingest(list)→query passes; data under tmp working_dir

---

## Step 6 — Storage backends: Postgres path (documented + mapping-tested) ⭐ strongest model

**Model tier:** STRONGEST · **Depends on:** S2/S4 · **Rollback:** keep file default; revert PG docs/scripts

### Context brief
File works today. This step makes `RAG_STORAGE_BACKEND=postgres` a **documented, mapping-tested** path. **On this host the PG path cannot be executed live** (pgvector absent, AGE absent, sudo blocked, peer-auth) — so live verification is a `@pytest.mark.skip`-unless-`PG_DSN` test; correctness rests on unit tests of the kwargs/env mapping plus a precise runbook.

### Tasks
1. `scripts/enable_postgres.md` runbook:
   ```sql
   -- as a superuser
   CREATE ROLE rag LOGIN PASSWORD '...';
   CREATE DATABASE rag OWNER rag;
   \c rag
   CREATE EXTENSION IF NOT EXISTS vector;      -- required for PGVectorStorage
   CREATE EXTENSION IF NOT EXISTS age CASCADE; -- required for PGGraphStorage
   ```
   Install: `apt install postgresql-17-pgvector postgresql-17-age` (names vary) — needs sudo.
2. `scripts/check_postgres.py`: connect with settings; assert `vector` (and optionally `age`) present; print actionable error otherwise.
3. `tests/test_storage_backends.py`:
   - `lightrag_kwargs()` mapping for both backends (no DB).
   - `postgres_env()` returns the 5 expected keys.
   - `@pytest.mark.slow` live test: skip unless `PG_DSN` set → init PG service, insert text content-list, query, cleanup.
4. **Alternative documented in README:** to avoid Apache AGE, use a **hybrid** — `graph_storage="NetworkXStorage"` (file) with Postgres for KV/vector/doc_status:
   ```python
   {"kv_storage":"PGKVStorage","vector_storage":"PGVectorStorage",
    "graph_storage":"NetworkXStorage","doc_status_storage":"PGDocStatusStorage"}
   ```
   Note graph data then lives on local disk, not PG.
5. Document caveats: backend switch does **not** migrate data; already-processed docs skip multimodal unless `/reprocess` used; `working_dir` must persist (holds parse cache + any file-backed stores).

### Verification
```bash
pytest tests/test_storage_backends.py -q                 # mapping tests, no DB
PG_DSN=postgresql://rag:...@localhost/rag pytest -q -m slow   # only if PG provisioned
python scripts/check_postgres.py                         # manual
```

### Exit criteria
- [ ] mapping/env tests pass without DB
- [ ] runbook reproducible (vector + age); `check_postgres.py` gives actionable errors
- [ ] hybrid (NetworkX graph) alternative documented
- [ ] reprocess + no-auto-migration caveats in README
- [ ] live PG test skips cleanly when `PG_DSN` unset

---

## Step 7 — Hardening: logging, errors, run script, limits

**Model tier:** default · **Depends on:** S4 · **Rollback:** revert these files

### Context brief
Operability: structured logs (no secrets), error→HTTP mapping with doc_status=failed, local run script, upload limits, fail-fast on bad PG config.

### Tasks
1. `app/logging.py`: structured config; scrub key material.
2. Error mapping: parse failure vs LLM timeout vs storage error → distinct codes; set doc_status `failed`.
3. `run.sh`: activate venv + `uvicorn app.main:app --reload`. README run section.
4. Startup guard: if backend=postgres run `check_postgres` → fail fast with clear message.
5. Upload size (env `MAX_UPLOAD_MB`) + extension allowlist enforced pre-save.

### Verification
```bash
./run.sh & curl -sf localhost:8000/health
pytest -q
```

### Exit criteria
- [ ] no secrets logged; failed process → doc_status=failed + actionable error
- [ ] bad PG config fails fast at startup; size/type limits enforced

---

## Invariants (verify after EVERY step)
1. `pytest -q` (fast suite) green.
2. `uvicorn app.main:app` boots in **file mode** with no external services.
3. No secrets in code/logs/responses.
4. `RAG_STORAGE_BACKEND` is the **only** switch between file and Postgres storage.
5. `rag_storage/`, `inputs/` never committed; `working_dir` documented as durable.
6. Pinned versions unchanged: `raganything==1.4.4`, `lightrag-hku==1.4.9.9`.

## Out of Scope (deferred)
Multi-tenant `WORKSPACE`, Milvus/Qdrant/Neo4j, LightRAG WebUI, GPU/MinerU tuning, reranker config, live PG provisioning automation.

## Plan Mutation Protocol
- **MinerU un-importable (no sudo for libGL):** keep building; defer live parsing; document. Code + mocked tests unaffected.
- **pgvector/AGE cannot be installed:** S6 stays mapping-tested + runbook; live test skipped. Does not block other steps.
- **Repo is 1.4.4 and cannot move to 1.5:** stay on 1.4.9.9 storage names (`PGGraphStorage`). If you later upgrade raganything past the `lightrag<1.5` boundary, re-verify storage names before switching to `PGTableGraphStorage`.
- Add steps with explicit deps + exit criteria; cite existing steps by title, never renumber.
