"""Tests for app.config storage-seam mapping."""

from app.config import Settings, get_settings


def test_file_backend_returns_empty_kwargs():
    s = Settings(rag_storage_backend="file")
    assert s.lightrag_kwargs() == {}


def test_postgres_backend_returns_pg_class_names():
    s = Settings(rag_storage_backend="postgres")
    kwargs = s.lightrag_kwargs()
    assert kwargs == {
        "kv_storage": "PGKVStorage",
        "vector_storage": "PGVectorStorage",
        "graph_storage": "PGGraphStorage",
        "doc_status_storage": "PGDocStatusStorage",
    }


def test_postgres_env_keys():
    s = Settings(rag_storage_backend="postgres", postgres_password="secret")
    env = s.postgres_env()
    assert set(env) == {
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DATABASE",
    }
    assert env["POSTGRES_PASSWORD"] == "secret"
    assert isinstance(env["POSTGRES_PORT"], str)


def test_env_override(monkeypatch):
    monkeypatch.setenv("RAG_STORAGE_BACKEND", "postgres")
    s = Settings()
    assert s.rag_storage_backend == "postgres"
    assert s.lightrag_kwargs()["graph_storage"] == "PGGraphStorage"


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
