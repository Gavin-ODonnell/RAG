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
