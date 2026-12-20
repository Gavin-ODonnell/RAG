"""Plain data records shared across the pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    """Text of one PDF page. ``page`` is 1-based."""

    file_name: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    """A piece of one page. ``chunk_index`` is 0-based across the whole document."""

    file_name: str
    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its cosine similarity to the query."""

    chunk_id: int
    file_name: str
    page: int
    text: str
    similarity: float
