"""Configuration layer.

Single pydantic-settings ``Settings`` object is the source of truth. The storage
seam lives here: ``lightrag_kwargs()`` maps ``RAG_STORAGE_BACKEND`` to LightRAG
1.4.9.9 storage class names.
"""

from functools import lru_cache
import os
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Storage backend selection
    rag_storage_backend: Literal["file", "postgres"] = "file"
    working_dir: str = "./rag_storage"

    # Parser
    parser: str = "mineru"
    parse_method: str = "auto"
    enable_image_processing: bool = True
    enable_table_processing: bool = True
    enable_equation_processing: bool = True

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""

    # Vision model
    vlm_model: str = "gpt-4o-mini"
    vlm_base_url: str = "https://api.openai.com/v1"
    vlm_api_key: str = ""

    # Embeddings
    embedding_model: str = "text-embedding-3-large"
    embedding_dim: int = 3072
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""

    # Postgres (only used when rag_storage_backend == "postgres")
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "rag"
    postgres_password: str = ""
    postgres_database: str = "rag"

    # Uploads
    max_upload_mb: int = 50
    allowed_extensions: str = (
        ".pdf,.jpg,.jpeg,.png,.bmp,.tiff,.tif,.gif,.webp,"
        ".doc,.docx,.ppt,.pptx,.xls,.xlsx,.txt,.md"
    )

    @property
    def allowed_extension_set(self) -> set[str]:
        return {
            e.strip().lower()
            for e in self.allowed_extensions.split(",")
            if e.strip()
        }

    def is_allowed_extension(self, filename: str) -> bool:
        return os.path.splitext(filename.lower())[1] in self.allowed_extension_set

    def lightrag_kwargs(self) -> dict:
        """Map the selected backend to LightRAG 1.4.9.9 storage class names.

        file     -> {} (LightRAG defaults: JsonKVStorage, NanoVectorDBStorage,
                    NetworkXStorage, JsonDocStatusStorage)
        postgres -> PG KV/vector/graph/doc_status stores
        """
        if self.rag_storage_backend == "postgres":
            return {
                "kv_storage": "PGKVStorage",
                "vector_storage": "PGVectorStorage",
                "graph_storage": "PGGraphStorage",
                "doc_status_storage": "PGDocStatusStorage",
            }
        return {}

    def postgres_env(self) -> dict:
        """Environment variables LightRAG's Postgres stores read at init."""
        return {
            "POSTGRES_HOST": self.postgres_host,
            "POSTGRES_PORT": str(self.postgres_port),
            "POSTGRES_USER": self.postgres_user,
            "POSTGRES_PASSWORD": self.postgres_password,
            "POSTGRES_DATABASE": self.postgres_database,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
