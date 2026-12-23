"""Offline integration test: ingest a text content-list then query.

Uses a real RAGAnything instance (file backend, tmp working dir) with mocked
LLM/VLM/embedding so nothing touches the network and no document parsing or
model download happens. Exercises the full pipeline wiring end to end.
"""

import numpy as np
import pytest

from app.config import Settings
from app.service import RAGService
from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.asyncio


def _mock_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    async def _call():
        # Entity/relation extraction expects a structured response; query just
        # needs a non-empty string. A concise answer works for both — extraction
        # simply yields no entities, which is fine for this wiring test.
        if "entity" in (system_prompt or "").lower():
            return "no entities"
        return "Paris is the capital of France."

    return _call()


def _mock_embed(dim):
    async def _embed(texts, **kwargs):
        return np.ones((len(texts), dim), dtype=np.float32)

    return _embed


async def test_offline_ingest_list_then_query(tmp_path):
    settings = Settings(
        rag_storage_backend="file",
        working_dir=str(tmp_path / "rag_storage"),
        embedding_dim=8,
    )
    service = RAGService(
        settings,
        llm_model_func=_mock_llm,
        vision_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=_mock_embed(8)),
    )
    await service.startup()
    try:
        content_list = [
            {"type": "text", "text": "Paris is the capital of France.", "page_idx": 0}
        ]
        doc_id = "integration-doc-1"
        await service.rag.insert_content_list(
            content_list, file_path="sample.txt", doc_id=doc_id
        )

        row = await service.status(doc_id)
        assert row is not None
        assert row.get("status") in {"processed", "PROCESSED"}

        answer = await service.query("What is the capital of France?", mode="hybrid")
        assert isinstance(answer, str)
        assert answer  # non-empty

        # Data landed under the tmp working dir.
        assert (tmp_path / "rag_storage").exists()
    finally:
        await service.shutdown()
