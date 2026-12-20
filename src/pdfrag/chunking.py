"""Page-bounded text chunking.

Each page is split into paragraphs (on blank lines); paragraphs are packed
greedily into chunks of at most ``size`` characters. Paragraphs that are too
long are split on sentence ends, and sentences that are still too long are
split on whitespace or, failing that, by characters. Every chunk after the
first on a page starts with the tail (about ``overlap`` characters, trimmed to
a word boundary) of the previous chunk; that prefix counts toward ``size``.
Chunks never span two pages, so each chunk cites exactly one page.
"""

import re

from pdfrag.models import Chunk, Page

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WHITESPACE = re.compile(r"\s+")

PARAGRAPH_SEP = "\n\n"
SENTENCE_SEP = " "


def chunk_pages(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    """Split pages into chunks of at most ``size`` characters, never crossing pages."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("chunk overlap must be >= 0 and smaller than the chunk size")

    chunks: list[Chunk] = []
    for page in pages:
        for text in _chunk_text(page.text, size, overlap):
            chunks.append(Chunk(page.file_name, page.page, len(chunks), text))
    return chunks


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    # Units are capped at size - overlap so the overlap prefix always fits.
    limit = size - overlap
    pieces = _pieces(text, limit)
    out: list[str] = []
    current = ""
    for sep, piece in pieces:
        if not current:
            current = piece
        elif len(current) + len(sep) + len(piece) <= size:
            current = current + sep + piece
        else:
            out.append(current)
            prefix = _overlap_prefix(current, min(overlap, size - len(piece) - 1))
            current = f"{prefix} {piece}" if prefix else piece
    if current:
        out.append(current)
    return out


def _pieces(text: str, limit: int) -> list[tuple[str, str]]:
    """Return ``(separator_before, text)`` units, each at most ``limit`` chars."""
    pieces: list[tuple[str, str]] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= limit:
            units = [paragraph]
        else:
            units = []
            for sentence in _SENTENCE_END.split(paragraph):
                sentence = sentence.strip()
                if not sentence:
                    continue
                units.extend([sentence] if len(sentence) <= limit else _hard_split(sentence, limit))
        for i, unit in enumerate(units):
            pieces.append((PARAGRAPH_SEP if i == 0 else SENTENCE_SEP, unit))
    return pieces


def _hard_split(text: str, limit: int) -> list[str]:
    """Split on whitespace into parts of at most ``limit`` chars; split long words by chars."""
    parts: list[str] = []
    current = ""
    for word in _WHITESPACE.split(text):
        if not word:
            continue
        while len(word) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.append(word[:limit])
            word = word[limit:]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= limit:
            current = f"{current} {word}"
        else:
            parts.append(current)
            current = word
    if current:
        parts.append(current)
    return parts


def _overlap_prefix(previous: str, n: int) -> str:
    """Last ``n`` chars of ``previous``, trimmed forward to the next word boundary."""
    if n <= 0:
        return ""
    if len(previous) <= n:
        return previous.strip()
    tail = previous[-n:]
    if not previous[-n - 1].isspace():
        match = re.search(r"\s", tail)
        if match:
            tail = tail[match.end():]
        # No whitespace at all: an unbreakable token, keep the character overlap.
    return tail.strip()
