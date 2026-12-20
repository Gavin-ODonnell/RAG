import textwrap
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

FONT = "Helvetica"
FONT_SIZE = 9
LEADING = 11
MARGIN = 40
WRAP_WIDTH = 110


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with one page per string; long lines wrap, "" gives a blank page."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(path), pagesize=letter)
    _, height = letter
    for text in pages:
        y = height - MARGIN
        c.setFont(FONT, FONT_SIZE)
        for line in text.split("\n"):
            wrapped = textwrap.wrap(line, WRAP_WIDTH, break_long_words=True) or [""]
            for part in wrapped:
                c.drawString(MARGIN, y, part)
                y -= LEADING
        c.showPage()
    c.save()
    return path


@pytest.fixture
def tmp_pdf_factory(tmp_path):
    """Return a callable ``(name, pages) -> Path`` creating PDFs in a temp dir."""

    def factory(name: str, pages: list[str]) -> Path:
        return make_pdf(tmp_path / name, pages)

    return factory
