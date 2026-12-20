"""Parsing and validating ``[n]`` citation markers in generated answers."""

import re

from pdfrag.models import Citation, Hit

# A bracketed list of numbers and ranges: [2], [1, 3], [6-7], [1, 3-4].
_DASH = r"[-\u2013\u2014]"
_ITEM = rf"\d+(?:\s*{_DASH}\s*\d+)?"
_CITATION = re.compile(rf"\[\s*({_ITEM}(?:\s*,\s*{_ITEM})*)\s*\]")
_RANGE = re.compile(rf"(\d+)\s*{_DASH}\s*(\d+)")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

# Ranges wider than this are not expanded; only their endpoints are kept.
MAX_RANGE_SPAN = 50


def parse_citation_numbers(text: str) -> list[int]:
    """Citation numbers in order of first appearance, without duplicates.

    Handles ``[2]``, ``[1, 3]``, ``[1][2]`` and ranges such as ``[1-3]``.
    """
    seen: dict[int, None] = {}
    for match in _CITATION.finditer(text):
        for item in match.group(1).split(","):
            for n in _expand(item.strip()):
                seen.setdefault(n, None)
    return list(seen)


def _expand(item: str) -> list[int]:
    m = _RANGE.fullmatch(item)
    if not m:
        return [int(item)]
    lo, hi = sorted((int(m.group(1)), int(m.group(2))))
    if hi - lo > MAX_RANGE_SPAN:
        return [lo, hi]
    return list(range(lo, hi + 1))


def resolve_citations(text: str, hits: list[Hit]) -> tuple[list[Citation], list[int]]:
    """Split the citations in ``text`` into valid ones and invalid numbers.

    ``[n]`` is valid when ``1 <= n <= len(hits)``, i.e. it names a context block
    that was actually given to the model.
    """
    valid: list[Citation] = []
    invalid: list[int] = []
    for n in parse_citation_numbers(text):
        if 1 <= n <= len(hits):
            hit = hits[n - 1]
            valid.append(Citation(n, hit.file_name, hit.page))
        else:
            invalid.append(n)
    return valid, invalid


def strip_think(text: str) -> str:
    """Remove ``<think>...</think>`` blocks and surrounding whitespace."""
    return _THINK.sub("", text).strip()


# Characters that can appear between the brackets of a citation marker.
_MARKER_CHARS = frozenset("0123456789,-\u2013\u2014")
# An open "[..." longer than this is released as plain text.
MAX_MARKER_LENGTH = 64


class CitationFilter:
    """Removes citation numbers that name no context block from streamed text.

    Text is fed in arbitrary fragments; the output is the same however the
    text is split. A possible marker (``[`` followed by digits, commas, dashes
    and spaces) is held back until it closes or turns out not to be a marker.
    In a closed marker, numbers outside ``1..n_sources`` are removed; a marker
    left empty is dropped together with the spaces before it. Spaces are held
    until the next character so that they can be dropped with a marker.
    """

    def __init__(self, n_sources: int):
        self.n_sources = n_sources
        self._space = ""
        self._marker: str | None = None

    def feed(self, text: str) -> str:
        """Filter the next fragment; returns the text that is safe to show now."""
        return "".join(self._step(ch) for ch in text)

    def flush(self) -> str:
        """Release anything still held back at the end of the stream."""
        out = self._space + (self._marker or "")
        self._space, self._marker = "", None
        return out

    def _step(self, ch: str) -> str:
        if self._marker is not None:
            if ch == "]":
                marker, self._marker = self._marker + ch, None
                return self._close(marker)
            if (ch in _MARKER_CHARS or ch.isspace()) and len(self._marker) < MAX_MARKER_LENGTH:
                self._marker += ch
                return ""
            released = self._space + self._marker
            self._space, self._marker = "", None
            return released + self._step(ch)
        if ch in " \t":
            self._space += ch
            return ""
        if ch == "[":
            self._marker = ch
            return ""
        out, self._space = self._space + ch, ""
        return out

    def _close(self, marker: str) -> str:
        space, self._space = self._space, ""
        if not _CITATION.fullmatch(marker):
            return space + marker
        numbers = parse_citation_numbers(marker)
        valid = [n for n in numbers if 1 <= n <= self.n_sources]
        if len(valid) == len(numbers):
            return space + marker
        if not valid:
            return ""
        return space + "[" + ", ".join(str(n) for n in valid) + "]"


def drop_invalid_citations(text: str, n_sources: int) -> str:
    """``text`` with citation numbers outside ``1..n_sources`` removed."""
    f = CitationFilter(n_sources)
    return f.feed(text) + f.flush()
