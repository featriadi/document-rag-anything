"""FastAPI application: uploads, status, reprocess, query."""

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.logging import configure_logging
from app.schemas import (
    DocumentAccepted,
    DocumentStatus,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from app.service import RAGService

logger = logging.getLogger(__name__)

INPUTS_DIR = Path("inputs")
_CHUNK = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    service = RAGService(get_settings())
    app.state.service = service
    app.state.tasks = set()
    await service.startup()
    try:
        yield
    finally:
        for task in list(app.state.tasks):
            task.cancel()
        await service.shutdown()


app = FastAPI(title="RAG-Anything Backend", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


def get_service(request: Request) -> RAGService:
    return request.app.state.service


def _spawn(request: Request, coro) -> None:
    task = asyncio.create_task(coro)
    request.app.state.tasks.add(task)
    task.add_done_callback(request.app.state.tasks.discard)


async def _run_process(service: RAGService, file_path: str, doc_id: str, **kwargs) -> None:
    """Run a background document process, recording failures on doc_status.

    RAGAnything sets doc_status=failed itself on parse/LLM/storage errors, but a
    failure before or around its own try-block (e.g. init) would otherwise be a
    silent lost task. We log an actionable, scrubbed message here too.
    """
    try:
        await service.process(file_path, doc_id, **kwargs)
    except Exception:  # noqa: BLE001 - background task must not raise unobserved
        logger.exception("Document processing failed for doc_id=%s", doc_id)


def _sanitize_filename(name: str | None) -> str:
    safe = Path(name or "").name.strip()
    if not safe or safe in {".", ".."}:
        return "upload"
    return safe


async def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with dest.open("wb") as out:
        while chunk := await upload.read(_CHUNK):
            total += len(chunk)
            if total > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="upload too large")
            out.write(chunk)
    return total


@app.get("/health", response_model=HealthResponse)
async def health(service: RAGService = Depends(get_service)) -> HealthResponse:
    info = service.health()
    return HealthResponse(
        status="ok" if info.get("parser_ok", True) else "degraded",
        backend=info.get("backend", "unknown"),
        parser_ok=bool(info.get("parser_ok", False)),
        parser_error=info.get("parser_error"),
    )


@app.post("/documents", response_model=DocumentAccepted, status_code=202)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    service: RAGService = Depends(get_service),
) -> DocumentAccepted:
    settings = get_settings()
    safe = _sanitize_filename(file.filename)
    if not settings.is_allowed_extension(safe):
        raise HTTPException(status_code=415, detail="unsupported file type")
    doc_id = uuid.uuid4().hex
    dest = INPUTS_DIR / f"{doc_id}_{safe}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    await _save_upload(file, dest, max_bytes)
    _spawn(request, _run_process(service, str(dest), doc_id))
    return DocumentAccepted(doc_id=doc_id, status="queued")


@app.get("/documents/{doc_id}", response_model=DocumentStatus)
async def get_document(
    doc_id: str,
    service: RAGService = Depends(get_service),
) -> DocumentStatus:
    row = await service.status(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="document not found")
    return DocumentStatus(
        doc_id=doc_id,
        status=row.get("status", "unknown"),
        file_path=row.get("file_path"),
        content_summary=row.get("content_summary"),
        error_msg=row.get("error_msg"),
        created_at=row.get("created_at"),
        updated_at=row.get("updated_at"),
        raw=row,
    )


@app.post("/documents/{doc_id}/reprocess", response_model=DocumentAccepted, status_code=202)
async def reprocess_document(
    doc_id: str,
    request: Request,
    service: RAGService = Depends(get_service),
) -> DocumentAccepted:
    row = await service.status(doc_id)
    if row is None:
        raise HTTPException(status_code=404, detail="document not found")
    file_path = row.get("file_path")
    if not file_path:
        raise HTTPException(status_code=409, detail="document has no stored file path")
    _spawn(request, _run_process(service, file_path, doc_id, force_multimodal_reprocess=True))
    return DocumentAccepted(doc_id=doc_id, status="queued")


@app.post("/query", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    service: RAGService = Depends(get_service),
) -> QueryResponse:
    answer = await service.query(body.query, mode=body.mode, multimodal=body.multimodal)
    if not isinstance(answer, str):
        answer = str(answer)
    return QueryResponse(query=body.query, mode=body.mode, answer=answer)
