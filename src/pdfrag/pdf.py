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
