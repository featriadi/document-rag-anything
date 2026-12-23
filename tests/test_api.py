"""API tests with a mocked RAGService (offline)."""

import asyncio

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app


class _MockService:
    def __init__(self):
        self.rows = {}
        self.processed = []
        self.queries = []
        self.health_info = {"backend": "file", "parser_ok": True}

    async def startup(self):
        return None

    async def shutdown(self):
        return None

    async def process(self, file_path, doc_id, force_multimodal_reprocess=False):
        self.processed.append((file_path, doc_id, force_multimodal_reprocess))
        self.rows[doc_id] = {
            "doc_id": doc_id,
            "status": "processed",
            "file_path": file_path,
        }
        return doc_id

    async def status(self, doc_id):
        return self.rows.get(doc_id)

    async def query(self, text, mode="hybrid", multimodal=None):
        self.queries.append((text, mode, multimodal))
        return f"answer:{text}"

    def health(self):
        return dict(self.health_info)


async def _drain(tasks):
    snapshot = list(tasks)
    if snapshot:
        await asyncio.gather(*snapshot, return_exceptions=True)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module, "INPUTS_DIR", tmp_path / "inputs")
    mock = _MockService()
    # Lifespan constructs RAGService(get_settings()); patch it to yield our mock
    # so no real RAGAnything is built.
    monkeypatch.setattr(main_module, "RAGService", lambda settings: mock)

    with TestClient(app) as c:
        c.mock = mock
        c.drain = lambda: c.portal.call(_drain, app.state.tasks)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["backend"] == "file"
    assert body["parser_ok"] is True


def test_upload_rejects_disallowed_extension(client):
    r = client.post(
        "/documents", files={"file": ("evil.exe", b"MZ", "application/octet-stream")}
    )
    assert r.status_code == 415
    assert client.mock.processed == []


def test_upload_returns_202_and_doc_id(client):
    r = client.post(
        "/documents",
        files={"file": ("../../evil.pdf", b"%PDF-1.4 test", "application/pdf")},
    )
    assert r.status_code == 202
    doc_id = r.json()["doc_id"]
    client.drain()
    assert doc_id
    saved = client.mock.processed[0][0]
    assert ".." not in saved
    assert saved.split("/")[-1] == f"{doc_id}_evil.pdf"


def test_status_404_then_200(client):
    assert client.get("/documents/nope").status_code == 404
    doc_id = client.post(
        "/documents", files={"file": ("a.pdf", b"data", "application/pdf")}
    ).json()["doc_id"]
    client.drain()
    r = client.get(f"/documents/{doc_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "processed"


def test_query_passthrough(client):
    r = client.post("/query", json={"query": "hi", "mode": "hybrid"})
    assert r.status_code == 200
    assert r.json() == {"query": "hi", "mode": "hybrid", "answer": "answer:hi"}
    assert client.mock.queries[-1][:2] == ("hi", "hybrid")


def test_reprocess_requires_existing_doc(client):
    assert client.post("/documents/nope/reprocess").status_code == 404
    doc_id = client.post(
        "/documents", files={"file": ("a.pdf", b"data", "application/pdf")}
    ).json()["doc_id"]
    client.drain()
    r = client.post(f"/documents/{doc_id}/reprocess")
    assert r.status_code == 202
    client.drain()
    assert client.mock.processed[-1][2] is True  # force_multimodal_reprocess


def test_upload_too_large_rejected(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    from app.config import get_settings

    get_settings.cache_clear()
    try:
        r = client.post(
            "/documents", files={"file": ("big.pdf", b"x" * 10, "application/pdf")}
        )
        assert r.status_code == 413
    finally:
        monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
        get_settings.cache_clear()


def test_background_process_failure_is_contained(client, caplog):
    async def boom(*args, **kwargs):
        raise RuntimeError("parse exploded")

    client.mock.process = boom

    with caplog.at_level("ERROR"):
        r = client.post(
            "/documents", files={"file": ("a.pdf", b"data", "application/pdf")}
        )
        assert r.status_code == 202
        client.drain()  # the failing task is awaited; exception must be swallowed

    assert any("parse exploded" in rec.getMessage() or "processing failed" in rec.getMessage()
               for rec in caplog.records)

