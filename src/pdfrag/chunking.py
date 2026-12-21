"""Page-bounded text chunking.

Each page is split into paragraphs (on blank lines); paragraphs are packed
greedily into chunks of at most ``size`` characters. Paragraphs that are too
long are split on sentence ends; sentences that are still too long (lists and
tables often have no sentence ends) are split on line breaks, then on
whitespace or, failing that, by characters. Every chunk after the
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
LINE_SEP = "\n"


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
            units = [(SENTENCE_SEP, paragraph)]
        else:
            units = []
            for sentence in _SENTENCE_END.split(paragraph):
                sentence = sentence.strip()
                if not sentence:
                    continue
                if len(sentence) <= limit:
                    units.append((SENTENCE_SEP, sentence))
                    continue
                # Lists and tables often have no sentence ends: cut between lines.
                for line in sentence.split("\n"):
                    line = line.strip()
                    if line:
                        units.extend((LINE_SEP, part) for part in ([line] if len(line) <= limit else _hard_split(line, limit)))
        for i, (sep, unit) in enumerate(units):
            pieces.append((PARAGRAPH_SEP if i == 0 else sep, unit))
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


MIN_OVERLAP = 10


def merge_chunks(texts: list[str]) -> str:
    """Join consecutive chunks of one page, dropping each chunk's overlap prefix.

    A chunk's prefix is a word-aligned tail of the chunk before it; it is
    recognised as the longest start of the chunk (at least ``MIN_OVERLAP``
    characters, ending before whitespace) that ends the previous chunk. Chunks
    that do not overlap, for instance because one between them was left out,
    are joined with a newline.
    """
    if not texts:
        return ""
    merged = texts[0]
    previous = texts[0]
    for text in texts[1:]:
        cut = _overlap_length(previous, text)
        rest = text[cut:].lstrip()
        if rest:
            merged = f"{merged}\n{rest}" if cut == 0 else f"{merged} {rest}"
        previous = text
    return merged


def _overlap_length(previous: str, text: str) -> int:
    for n in range(min(len(previous), len(text)), MIN_OVERLAP - 1, -1):
        if (n == len(text) or text[n].isspace()) and previous.endswith(text[:n]):
            return n
    return 0
