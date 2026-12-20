"""Ingest pipeline: PDF -> pages -> chunks -> injection scores -> embeddings -> store.

Each file is handled independently, so one unreadable PDF in a folder does not
stop the others from being ingested.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import psycopg

from pdfrag import store
from pdfrag.chunking import chunk_pages
from pdfrag.config import Settings
from pdfrag.embed import Embedder
from pdfrag.pdf import extract_pages, strip_repeated_lines

EMPTY_MESSAGE = "no extractable text (scanned PDF?)"
UNCHANGED_MESSAGE = "unchanged"

Status = Literal["ingested", "skipped", "empty", "error"]


class InjectionScanner(Protocol):
    """Scores texts for prompt injection."""

    def score(self, texts: list[str]) -> list[float]:
        """Probability (0..1) that each text is a prompt-injection attempt."""
        ...


@dataclass
class IngestReport:
    """Outcome of ingesting one file. ``flagged`` holds ``(page, score)`` pairs."""

    file_name: str
    status: Status
    chunks: int = 0
    flagged: list[tuple[int, float]] = field(default_factory=list)
    message: str = ""


def ingest_path(
    conn: psycopg.Connection,
    path: Path,
    embedder: Embedder,
    settings: Settings,
    scanner: InjectionScanner | None = None,
) -> list[IngestReport]:
    """Ingest a PDF file, or every ``*.pdf`` directly inside a folder (sorted by name).

    Raises ``FileNotFoundError`` if ``path`` does not exist.
    """
    return [
        _ingest_file(conn, file, embedder, settings, scanner) for file in find_pdfs(Path(path))
    ]


def find_pdfs(path: Path) -> list[Path]:
    """``[path]`` for a file; the PDFs directly inside a folder, sorted by name."""
    if path.is_dir():
        return sorted(
            (p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda p: p.name,
        )
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"No such file or folder: {path}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ingest_file(
    conn: psycopg.Connection,
    path: Path,
    embedder: Embedder,
    settings: Settings,
    scanner: InjectionScanner | None,
) -> IngestReport:
    name = path.name
    try:
        return _ingest_one(conn, path, embedder, settings, scanner)
    except psycopg.Error:
        raise  # the database is shared by every file: stop, don't report per file
    except Exception as exc:
        return IngestReport(name, "error", message=_describe(exc))


def _ingest_one(
    conn: psycopg.Connection,
    path: Path,
    embedder: Embedder,
    settings: Settings,
    scanner: InjectionScanner | None,
) -> IngestReport:
    name = path.name
    file_hash = file_sha256(path)
    existing = store.document_name(conn, file_hash)
    if existing is not None:
        message = UNCHANGED_MESSAGE if existing == name else f"same content as {existing}"
        return IngestReport(name, "skipped", message=message)
    pages = extract_pages(path)

    if settings.strip_boilerplate:
        pages = strip_repeated_lines(pages)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        return IngestReport(name, "empty", message=EMPTY_MESSAGE)

    texts = [c.text for c in chunks]
    scores = [float(s) for s in scanner.score(texts)] if scanner is not None else None
    embeddings = embedder.embed_documents(texts)
    store.replace_document(conn, name, file_hash, len(pages), chunks, embeddings, scores)

    flagged = (
        [(c.page, s) for c, s in zip(chunks, scores) if s >= settings.injection_threshold]
        if scores is not None
        else []
    )
    return IngestReport(name, "ingested", chunks=len(chunks), flagged=flagged)


def _describe(exc: Exception) -> str:
    text = str(exc).strip()
    if isinstance(exc, OSError) and exc.strerror:
        text = exc.strerror
    return text or type(exc).__name__
