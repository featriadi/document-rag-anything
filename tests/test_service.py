"""Tests for RAGService with mocked model functions (offline, no network)."""

import asyncio

import numpy as np
import pytest

from app.config import Settings
from app.service import RAGService

pytestmark = pytest.mark.asyncio


class _FakeDocStatus:
    def __init__(self):
        self._rows = {}

    async def get_by_id(self, doc_id):
        return self._rows.get(doc_id)

    def set(self, doc_id, row):
        self._rows[doc_id] = row


class _FakeLightrag:
    def __init__(self):
        self.doc_status = _FakeDocStatus()


class _FakeRag:
    """Minimal RAGAnything stand-in capturing calls."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.lightrag = _FakeLightrag()
        self.processed = []
        self.active = 0
        self.max_active = 0
        self.query_calls = []
        self.finalized = False

    async def process_document_complete(self, file_path, doc_id=None, **kwargs):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0.02)  # simulate work so overlap would be observable
        self.active -= 1
        self.processed.append((file_path, doc_id, kwargs))
        self.lightrag.doc_status.set(
            doc_id, {"doc_id": doc_id, "status": "processed"}
        )
        return None  # real method returns None

    async def aquery(self, text, mode="hybrid", **kwargs):
        self.query_calls.append(("text", text, mode))
        return f"answer:{text}"

    async def aquery_with_multimodal(self, text, multimodal_content=None, mode="mix", **kwargs):
        self.query_calls.append(("multimodal", text, mode, multimodal_content))
        return f"mmanswer:{text}"

    async def finalize_storages(self):
        self.finalized = True

    def check_parser_installation(self):
        return True


def _echo_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    async def _call():
        return f"echo:{prompt}"

    return _call()


def _fixed_embed(dim):
    async def _embed(texts, **kwargs):
        return np.ones((len(texts), dim), dtype=np.float32)

    return _embed


@pytest.fixture
def service():
    settings = Settings(rag_storage_backend="file", embedding_dim=8)
    captured = {}

    def factory(**kwargs):
        fake = _FakeRag(**kwargs)
        captured["rag"] = fake
        return fake

    svc = RAGService(
        settings,
        llm_model_func=_echo_llm,
        vision_model_func=_echo_llm,
        embedding_func=_fixed_embed(8),
        rag_factory=factory,
    )
    svc._captured = captured
    return svc


async def test_startup_builds_rag(service):
    await service.startup()
    rag = service._captured["rag"]
    assert service.rag is rag
    assert "config" in rag.kwargs
    assert rag.kwargs["lightrag_kwargs"] == {}  # file backend


async def test_process_returns_doc_id_and_sets_status(service):
    await service.startup()
    returned = await service.process("/tmp/x.pdf", "doc-1")
    assert returned == "doc-1"
    row = await service.status("doc-1")
    assert row["status"] == "processed"


async def test_process_serialized_by_lock(service):
    await service.startup()
    # Launch concurrently; the lock must prevent overlap.
    await asyncio.gather(
        service.process("/tmp/a.pdf", "doc-a"),
        service.process("/tmp/b.pdf", "doc-b"),
    )
    rag = service._captured["rag"]
    assert rag.max_active == 1  # never overlapped


async def test_query_text_and_multimodal(service):
    await service.startup()
    assert await service.query("hello", mode="hybrid") == "answer:hello"
    mm = [{"type": "table", "table_data": "a,b\n1,2"}]
    assert await service.query("t", mode="mix", multimodal=mm) == "mmanswer:t"


async def test_health_ok(service):
    await service.startup()
    h = service.health()
    assert h["backend"] == "file"
    assert h["parser_ok"] is True


async def test_shutdown_finalizes(service):
    await service.startup()
    await service.shutdown()
    assert service._captured["rag"].finalized is True
