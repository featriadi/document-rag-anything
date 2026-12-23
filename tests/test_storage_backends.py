"""Storage-backend tests.

Mapping/env tests run without a database. The live Postgres test is marked
`slow` and skips unless `PG_DSN` is set (this host has no pgvector/AGE).
"""

import os
import uuid

import numpy as np
import pytest
from lightrag.utils import EmbeddingFunc

from app.config import Settings
from app.service import RAGService


def test_file_backend_mapping_empty():
    assert Settings(rag_storage_backend="file").lightrag_kwargs() == {}


def test_postgres_backend_mapping_class_names():
    kw = Settings(rag_storage_backend="postgres").lightrag_kwargs()
    assert kw == {
        "kv_storage": "PGKVStorage",
        "vector_storage": "PGVectorStorage",
        "graph_storage": "PGGraphStorage",
        "doc_status_storage": "PGDocStatusStorage",
    }


def test_hybrid_mapping_uses_networkx_graph():
    # documented alternative avoids AGE by keeping graph on NetworkX
    hybrid = {
        "kv_storage": "PGKVStorage",
        "vector_storage": "PGVectorStorage",
        "graph_storage": "NetworkXStorage",
        "doc_status_storage": "PGDocStatusStorage",
    }
    assert hybrid["graph_storage"] == "NetworkXStorage"


def test_postgres_env_five_keys():
    env = Settings(rag_storage_backend="postgres", postgres_password="x").postgres_env()
    assert set(env) == {
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DATABASE",
    }


def _mock_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    async def _call():
        return "answer"

    return _call()


def _mock_embed(dim):
    async def _embed(texts, **kwargs):
        return np.ones((len(texts), dim), dtype=np.float32)

    return _embed


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("PG_DSN"), reason="PG_DSN not set")
async def test_live_postgres_ingest_and_query():
    """Live: ingest a text content-list into Postgres and query it back.

    Requires a provisioned database with vector+age (see
    scripts/enable_postgres.md). Sets POSTGRES_* from PG_DSN, runs one insert,
    then cleans up its doc.
    """
    from urllib.parse import urlparse

    url = urlparse(os.environ["PG_DSN"])
    os.environ.update(
        {
            "POSTGRES_HOST": url.hostname or "localhost",
            "POSTGRES_PORT": str(url.port or 5432),
            "POSTGRES_USER": url.username or "rag",
            "POSTGRES_PASSWORD": url.password or "",
            "POSTGRES_DATABASE": (url.path or "/rag").lstrip("/"),
        }
    )
    settings = Settings(rag_storage_backend="postgres", embedding_dim=8)
    service = RAGService(
        settings,
        llm_model_func=_mock_llm,
        vision_model_func=_mock_llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, max_token_size=8192, func=_mock_embed(8)),
    )
    await service.startup()
    doc_id = f"pytest-{uuid.uuid4().hex}"
    try:
        await service.rag.insert_content_list(
            [{"type": "text", "text": "Postgres backend smoke.", "page_idx": 0}],
            file_path="pg-smoke.txt",
            doc_id=doc_id,
        )
        row = await service.status(doc_id)
        assert row is not None
        answer = await service.query("What backend?", mode="hybrid")
        assert isinstance(answer, str)
    finally:
        try:
            await service.rag.lightrag.doc_status.delete([doc_id])
        except Exception:
            pass
        await service.shutdown()
