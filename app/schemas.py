"""Request/response schemas for the HTTP API."""

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str
    mode: str = "hybrid"
    multimodal: list[dict[str, Any]] | None = None


class QueryResponse(BaseModel):
    query: str
    mode: str
    answer: str


class DocumentAccepted(BaseModel):
    doc_id: str
    status: str = "queued"


class DocumentStatus(BaseModel):
    doc_id: str
    status: str
    file_path: str | None = None
    content_summary: str | None = None
    error_msg: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    raw: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    backend: str
    parser_ok: bool = False
    parser_error: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
