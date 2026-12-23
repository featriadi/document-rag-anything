"""Hardening tests: secret scrubbing, upload allowlist, PG startup guard."""

import logging
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.logging import SecretScrubFilter, _scrub
from app.service import RAGService


def test_scrub_redacts_bearer_and_keys():
    assert "***" in _scrub("Authorization: Bearer abc123def456")
    assert "sk-secretsecret" not in _scrub("key sk-secretsecret123")
    assert "***" in _scrub("api_key=supersecretvalue")


def test_secret_filter_scrubs_record_message():
    f = SecretScrubFilter()
    rec = logging.LogRecord("x", logging.INFO, __file__, 1,
                            "call with api_key=supersecretvalue", None, None)
    f.filter(rec)
    assert "supersecretvalue" not in rec.getMessage()


def test_allowed_extension():
    s = Settings()
    assert s.is_allowed_extension("doc.pdf")
    assert s.is_allowed_extension("PIC.PNG")
    assert not s.is_allowed_extension("evil.exe")
    assert not s.is_allowed_extension("noext")


class _MockConn:
    def __init__(self, rows):
        self._rows = rows
        self.closed = False

    async def fetch(self, query, *args):
        return self._rows

    async def close(self):
        self.closed = True


async def test_pg_guard_fails_without_vector(monkeypatch):
    import asyncpg

    async def fake_connect(dsn):
        return _MockConn(rows=[])  # nothing installed

    monkeypatch.setattr(asyncpg, "connect", fake_connect)
    s = Settings(rag_storage_backend="postgres")
    svc = RAGService(s)
    with pytest.raises(RuntimeError, match="pgvector"):
        await svc._verify_postgres()


async def test_pg_guard_passes_with_vector_and_age(monkeypatch):
    import asyncpg

    rows = [
        {"name": "vector", "installed_version": "0.8.0"},
        {"name": "age", "installed_version": "1.5.0"},
    ]

    async def fake_connect(dsn):
        return _MockConn(rows=rows)

    monkeypatch.setattr(asyncpg, "connect", fake_connect)
    s = Settings(rag_storage_backend="postgres")
    svc = RAGService(s)
    await svc._verify_postgres()  # no raise


async def test_pg_guard_requires_age_for_pg_graph(monkeypatch):
    import asyncpg

    rows = [{"name": "vector", "installed_version": "0.8.0"}]  # no age

    async def fake_connect(dsn):
        return _MockConn(rows=rows)

    monkeypatch.setattr(asyncpg, "connect", fake_connect)
    s = Settings(rag_storage_backend="postgres")
    svc = RAGService(s)
    with pytest.raises(RuntimeError, match="Apache AGE"):
        await svc._verify_postgres()


async def test_pg_guard_connect_error_is_actionable(monkeypatch):
    import asyncpg

    async def fake_connect(dsn):
        raise OSError("connection refused")

    monkeypatch.setattr(asyncpg, "connect", fake_connect)
    svc = RAGService(Settings(rag_storage_backend="postgres"))
    with pytest.raises(RuntimeError, match="cannot connect to Postgres"):
        await svc._verify_postgres()
