"""RAGService: async lifecycle + serialized processing over RAGAnything.

Wraps a single ``RAGAnything`` instance. Document processing is serialized with
an ``asyncio.Lock`` as a deliberate design choice (serialize the heavy parse and
avoid duplicate ``doc_status`` writes); LightRAG 1.4.9.9 itself queues busy
inserts rather than raising, so the lock is not a framework requirement.
"""

import asyncio
import os
import sys
from functools import partial

from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

from app.config import Settings, get_settings

_IMAGE_MIME = "image/jpeg"


def build_llm_func(settings: Settings):
    async def llm_model_func(
        prompt, system_prompt=None, history_messages=None, **kwargs
    ):
        return await openai_complete_if_cache(
            settings.llm_model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages or [],
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            **kwargs,
        )

    return llm_model_func


def build_vision_func(settings: Settings, llm_model_func):
    async def vision_model_func(
        prompt,
        system_prompt=None,
        history_messages=None,
        image_data=None,
        messages=None,
        **kwargs,
    ):
        if messages:
            return await openai_complete_if_cache(
                settings.vlm_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                base_url=settings.vlm_base_url,
                api_key=settings.vlm_api_key,
                **kwargs,
            )
        if image_data:
            return await openai_complete_if_cache(
                settings.vlm_model,
                "",
                system_prompt=None,
                history_messages=[],
                messages=[
                    {"role": "system", "content": system_prompt or ""},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{_IMAGE_MIME};base64,{image_data}"
                                },
                            },
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
                base_url=settings.vlm_base_url,
                api_key=settings.vlm_api_key,
                **kwargs,
            )
        return await llm_model_func(
            prompt, system_prompt=system_prompt, history_messages=history_messages, **kwargs
        )

    return vision_model_func


def build_embedding_func(settings: Settings) -> EmbeddingFunc:
    return EmbeddingFunc(
        embedding_dim=settings.embedding_dim,
        max_token_size=8192,
        func=partial(
            openai_embed.func,
            model=settings.embedding_model,
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
        ),
    )


def build_rag_config(settings: Settings) -> RAGAnythingConfig:
    return RAGAnythingConfig(
        working_dir=settings.working_dir,
        parser=settings.parser,
        parse_method=settings.parse_method,
        enable_image_processing=settings.enable_image_processing,
        enable_table_processing=settings.enable_table_processing,
        enable_equation_processing=settings.enable_equation_processing,
    )


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        llm_model_func=None,
        vision_model_func=None,
        embedding_func=None,
        rag_factory=None,
    ):
        self.settings = settings or get_settings()
        self._lock = asyncio.Lock()
        self.rag = None
        self._llm_model_func = llm_model_func
        self._vision_model_func = vision_model_func
        self._embedding_func = embedding_func
        self._rag_factory = rag_factory

    async def startup(self) -> None:
        # RAGAnything's parser check shells out to `mineru`; ensure the venv's
        # scripts dir is on PATH regardless of how the app was launched.
        bin_dir = os.path.dirname(sys.executable)
        if bin_dir and bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

        if self.settings.rag_storage_backend == "postgres":
            os.environ.update(self.settings.postgres_env())
            await self._verify_postgres()

        llm = self._llm_model_func or build_llm_func(self.settings)
        vision = self._vision_model_func or build_vision_func(self.settings, llm)
        embed = self._embedding_func or build_embedding_func(self.settings)

        if self._rag_factory is not None:
            self.rag = self._rag_factory(
                config=build_rag_config(self.settings),
                llm_model_func=llm,
                vision_model_func=vision,
                embedding_func=embed,
                lightrag_kwargs=self.settings.lightrag_kwargs(),
            )
            return

        self.rag = RAGAnything(
            config=build_rag_config(self.settings),
            llm_model_func=llm,
            vision_model_func=vision,
            embedding_func=embed,
            lightrag_kwargs=self.settings.lightrag_kwargs(),
        )

    async def shutdown(self) -> None:
        if self.rag is not None:
            await self.rag.finalize_storages()

    async def _verify_postgres(self) -> None:
        """Fail fast if the Postgres backend is misconfigured.

        Checks connectivity and that pgvector (and AGE unless the graph store is
        file-backed NetworkX) are installed. Raises RuntimeError with an
        actionable message so a bad config surfaces at startup, not first query.
        """
        try:
            import asyncpg
        except ImportError as exc:  # pragma: no cover - dependency present
            raise RuntimeError("asyncpg is required for the postgres backend") from exc

        s = self.settings
        dsn = (
            f"postgresql://{s.postgres_user}:{s.postgres_password}"
            f"@{s.postgres_host}:{s.postgres_port}/{s.postgres_database}"
        )
        try:
            conn = await asyncpg.connect(dsn)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"cannot connect to Postgres at {s.postgres_host}:{s.postgres_port}"
                f"/{s.postgres_database}: {exc}. Check POSTGRES_* in .env."
            ) from exc
        try:
            rows = await conn.fetch(
                "SELECT name, installed_version FROM pg_available_extensions "
                "WHERE name = ANY($1::text[])",
                ["vector", "age"],
            )
            installed = {r["name"]: r["installed_version"] for r in rows}
            if not installed.get("vector"):
                raise RuntimeError(
                    "pgvector extension is not installed in the target database. "
                    "Run: CREATE EXTENSION vector;  (see scripts/enable_postgres.md)"
                )
            wants_pg_graph = s.lightrag_kwargs().get("graph_storage") == "PGGraphStorage"
            if wants_pg_graph and not installed.get("age"):
                raise RuntimeError(
                    "graph_storage=PGGraphStorage requires Apache AGE, which is not "
                    "installed. Install AGE or switch to graph_storage=NetworkXStorage."
                )
        finally:
            await conn.close()

    async def process(
        self,
        file_path: str,
        doc_id: str,
        force_multimodal_reprocess: bool = False,
    ) -> str:
        """Process a document. Returns the caller-supplied ``doc_id``.

        ``process_document_complete`` returns None, so the doc_id is echoed back
        rather than read from a return value.
        """
        async with self._lock:
            await self.rag.process_document_complete(
                file_path,
                doc_id=doc_id,
                force_multimodal_reprocess=force_multimodal_reprocess,
            )
        return doc_id

    async def status(self, doc_id: str):
        return await self.rag.lightrag.doc_status.get_by_id(doc_id)

    async def query(self, text: str, mode: str = "hybrid", multimodal=None):
        if multimodal:
            return await self.rag.aquery_with_multimodal(
                text, multimodal_content=multimodal, mode=mode
            )
        return await self.rag.aquery(text, mode=mode)

    def health(self) -> dict:
        result = {"backend": self.settings.rag_storage_backend}
        try:
            result["parser_ok"] = bool(
                self.rag is not None and self.rag.check_parser_installation()
            )
        except Exception as exc:  # noqa: BLE001 - health must never raise
            result["parser_ok"] = False
            result["parser_error"] = str(exc)
        return result
