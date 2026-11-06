"""Centralised, validated configuration (Pydantic Settings).

Values come from environment variables and an optional ``.env`` file. Secrets are
``SecretStr`` with no defaults, so nothing sensitive lives in source code.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Fields that influence research outcomes. Only these enter the config hash, so
# changing a hostname or password never changes experiment identity.
RESEARCH_FIELDS = (
    "llm_model",
    "llm_temperature",
    "llm_seed",
    "llm_num_ctx",
    "llm_max_output_tokens",
    "tokenizer_name",
    "tokenizer_revision",
    "embedding_model",
    "embedding_revision",
    "embedding_device",
    "memory_method",
    "storage_budget_b",
    "retrieval_budget_r",
    "session_window_turns",
    "retrieval_mode",
    "retrieval_rrf_k",
    "extract_from_assistant",
)


class Settings(BaseSettings):
    """All runtime configuration for the project."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", case_sensitive=False
    )

    app_env: Literal["development", "testing", "production"] = "development"
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"

    # Relational (authoritative)
    db_backend: Literal["auto", "mysql", "sqlite"] = "auto"
    allow_sqlite_fallback: bool = True
    sqlite_path: str = "data/memcomp.db"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3307
    mysql_database: str = "memcomp"
    mysql_user: str = "memcomp"
    mysql_password: SecretStr | None = None

    # Graph (derived)
    graph_backend: Literal["auto", "neo4j", "networkx"] = "auto"
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr | None = None

    # LLM
    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    llm_seed: int = 42
    llm_num_ctx: int = Field(8192, ge=512)
    llm_max_output_tokens: int = Field(1024, ge=16)
    llm_timeout_s: float = Field(180.0, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=10)

    # Tokenizer
    tokenizer_name: str = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer_revision: str | None = None

    # Embeddings (M-I..M-III retrieval)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str | None = None
    embedding_device: Literal["cpu", "mps"] = "cpu"  # cpu = deterministic

    # Shared first-stage retrieval for M-I..M-IV (identical for all methods; ablate globally)
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    retrieval_rrf_k: int = Field(60, ge=1)

    # Memory method used by the agent at session end
    memory_method: Literal["uncompacted", "full_history", "truncation", "naive_summary",
                           "M-I", "M-II", "M-III", "M-IV"] = "uncompacted"

    # Budgets: B (storage) and R (retrieval) are deliberately separate settings.
    storage_budget_b: int = Field(4096, gt=0)
    retrieval_budget_r: int = Field(2048, gt=0)

    # Agent
    default_scope: str = "default"
    session_window_turns: int = Field(6, ge=0)
    extract_from_assistant: bool = False

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.retrieval_budget_r + self.llm_max_output_tokens >= self.llm_num_ctx:
            raise ValueError(
                "RETRIEVAL_BUDGET_R + LLM_MAX_OUTPUT_TOKENS must be smaller than LLM_NUM_CTX "
                "or Ollama would silently truncate the prompt."
            )
        if not self.tokenizer_revision:
            self.tokenizer_revision = None
        if not self.embedding_revision:
            self.embedding_revision = None
        return self

    @property
    def sqlite_file(self) -> Path:
        p = Path(self.sqlite_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.sqlite_file}"

    def mysql_url(self) -> str:
        pw = self.mysql_password.get_secret_value() if self.mysql_password else ""
        return (
            f"mysql+pymysql://{quote_plus(self.mysql_user)}:{quote_plus(pw)}@"
            f"{self.mysql_host}:{self.mysql_port}/{self.mysql_database}?charset=utf8mb4"
        )

    def research_config(self) -> dict[str, Any]:
        """The subset of settings that defines an experiment configuration."""
        return {k: getattr(self, k) for k in RESEARCH_FIELDS}

    def config_hash(self, extra: dict[str, Any] | None = None) -> str:
        """Deterministic SHA-256 over research config (+ optional extra fields)."""
        return config_hash({**self.research_config(), **(extra or {})})


def config_hash(data: dict[str, Any]) -> str:
    """Stable hash of a JSON-serialisable dict (sorted keys)."""
    blob = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings instance (cleared in tests via ``get_settings.cache_clear()``)."""
    return Settings()
