"""Application settings, overridable through ``RAG_``-prefixed environment variables."""

import dataclasses
import os
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ENV_PREFIX = "RAG_"
DOTENV = Path(".env")
RETRIEVAL_MODES = ("hybrid", "vector")
CONTEXT_MODES = ("page", "chunk")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    database_url: str = "postgresql://rag:rag@localhost:5433/rag"
    db_schema: str = "public"
    llm_model: str = "qwen3:8b"
    llm_temperature: float = 0.0
    llm_context: int = 16384
    embed_model: str = "BAAI/bge-base-en-v1.5"
    embed_device: str = "cpu"
    injection_model: str = "protectai/deberta-v3-base-prompt-injection-v2"
    top_k: int = 8
    min_similarity: float = 0.5
    injection_threshold: float = 0.9
    chunk_size: int = 1500
    chunk_overlap: int = 100
    upload_dir: str = "data/uploads"
    retrieval: str = "hybrid"
    context: str = "page"
    strip_boilerplate: bool = True

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError(f"{ENV_PREFIX}CHUNK_SIZE must be at least 1, got {self.chunk_size}")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                f"{ENV_PREFIX}CHUNK_OVERLAP must be at least 0 and smaller than"
                f" {ENV_PREFIX}CHUNK_SIZE ({self.chunk_size}), got {self.chunk_overlap}"
            )
        if self.retrieval not in RETRIEVAL_MODES:
            raise ValueError(
                f"{ENV_PREFIX}RETRIEVAL must be one of {', '.join(RETRIEVAL_MODES)}, got {self.retrieval!r}"
            )
        if self.context not in CONTEXT_MODES:
            raise ValueError(
                f"{ENV_PREFIX}CONTEXT must be one of {', '.join(CONTEXT_MODES)}, got {self.context!r}"
            )
        if self.top_k < 1:
            raise ValueError(f"{ENV_PREFIX}TOP_K must be at least 1, got {self.top_k}")

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None, dotenv: Path | None = None
    ) -> "Settings":
        """Build settings from ``env``, with values from a ``.env`` file underneath.

        Each field reads ``RAG_<FIELD_NAME_UPPER>`` and is cast to the field's type.
        With no ``env``, ``os.environ`` is used and ``.env`` in the working
        directory is read as well; a variable set in the real environment wins.
        """
        if env is None:
            env = os.environ
            dotenv = DOTENV if dotenv is None else dotenv
        if dotenv is not None:
            env = {**read_dotenv(dotenv), **env}
        types = typing.get_type_hints(cls)
        values: dict[str, object] = {}
        for field in dataclasses.fields(cls):
            raw = env.get(ENV_PREFIX + field.name.upper())
            if raw is None:
                continue
            try:
                values[field.name] = _cast(types[field.name], raw)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid value for {ENV_PREFIX}{field.name.upper()}: {raw!r}"
                ) from exc
        return cls(**values)


def read_dotenv(path: Path) -> dict[str, str]:
    """``KEY=value`` pairs from a ``.env`` file; ``{}`` if it does not exist.

    Blank lines and ``#`` comments are skipped, an ``export`` prefix is allowed,
    and matching single or double quotes around a value are removed.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    values: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _cast(kind: type, raw: str) -> object:
    if kind is bool:
        word = raw.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
        raise ValueError(raw)
    return kind(raw)
