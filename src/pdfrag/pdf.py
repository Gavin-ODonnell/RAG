"""Per-page text extraction from PDF files."""

import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from pdfrag.models import Page

__all__ = ["PdfReadError", "extract_pages", "clean_text"]

_HSPACE = re.compile(r"[^\S\n]+")  # whitespace other than newlines
_SPACE_AROUND_NEWLINE = re.compile(r" ?\n ?")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Remove NUL bytes, collapse horizontal whitespace, keep paragraph breaks."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _HSPACE.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def extract_pages(path: Path) -> list[Page]:
    """Return the text of every page of ``path``; page numbers are 1-based.

    Raises ``PdfReadError`` for corrupt or password-protected files.
    """
    path = Path(path)
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            # Files with only an owner password open with an empty user password.
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:  # unsupported encryption algorithms, etc.
                raise PdfReadError("encrypted (password-protected PDF)") from exc
            if not unlocked:
                raise PdfReadError("encrypted (password-protected PDF)")
        return [
            Page(file_name=path.name, page=number, text=clean_text(page.extract_text() or ""))
            for number, page in enumerate(reader.pages, start=1)
        ]
    except (PdfReadError, OSError):
        raise
    except Exception as exc:  # malformed structures surface as assorted errors in pypdf
        raise PdfReadError(f"cannot read PDF: {exc}") from exc


_ROMAN = re.compile(r"[ivxlcdm]+", re.IGNORECASE)


def strip_repeated_lines(pages: list[Page], min_pages: int = 3, min_share: float = 0.5) -> list[Page]:
    """Remove running headers, footers and page numbers.

    A line counts as boilerplate when, with digit runs and bare roman numerals
    normalized (so "Page 4" matches "Page 5"), it appears on at least
    ``min_pages`` pages and at least ``min_share`` of all pages. Documents with
    fewer than ``min_pages`` pages are returned unchanged.
    """
    if len(pages) < min_pages:
        return pages
    counts: dict[str, int] = {}
    for page in pages:
        for key in {_line_key(line) for line in page.text.splitlines() if line.strip()}:
            counts[key] = counts.get(key, 0) + 1
    needed = max(min_pages, min_share * len(pages))
    boilerplate = {key for key, n in counts.items() if n >= needed}
    if not boilerplate:
        return pages
    cleaned = []
    for page in pages:
        kept = [line for line in page.text.splitlines() if not line.strip() or _line_key(line) not in boilerplate]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        cleaned.append(Page(page.file_name, page.page, text))
    return cleaned


def _line_key(line: str) -> str:
    line = " ".join(line.split())
    if _ROMAN.fullmatch(line):
        return "#"
    return re.sub(r"\d+", "#", line)
