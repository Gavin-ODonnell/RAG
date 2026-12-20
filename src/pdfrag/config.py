"""Application settings, overridable through ``RAG_``-prefixed environment variables."""

import dataclasses
import os
import typing
from collections.abc import Mapping
from dataclasses import dataclass

ENV_PREFIX = "RAG_"


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    db_schema: str = "public"
    llm_model: str = "qwen3:8b"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "cpu"
    injection_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    top_k: int = 5
    min_similarity: float = 0.5
    injection_threshold: float = 0.9
    chunk_size: int = 1500
    chunk_overlap: int = 100
    upload_dir: str = "data/uploads"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from ``env`` (defaults to ``os.environ``).

        Each field reads ``RAG_<FIELD_NAME_UPPER>`` and is cast to the field's type.
        """
        if env is None:
            env = os.environ
        types = typing.get_type_hints(cls)
        values: dict[str, object] = {}
        for field in dataclasses.fields(cls):
            raw = env.get(ENV_PREFIX + field.name.upper())
            if raw is None:
                continue
            try:
                values[field.name] = types[field.name](raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid value for {ENV_PREFIX}{field.name.upper()}: {raw!r}"
                ) from exc
        return cls(**values)
