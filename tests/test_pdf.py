import pypdf

from pdfrag.models import Page
from pdfrag.pdf import extract_pages


def test_extract_pages_numbers_and_text(tmp_pdf_factory):
    path = tmp_pdf_factory(
        "three.pdf",
        ["Alpha page talks about apples.", "Bravo page talks about boats.", "Charlie page talks about cats."],
    )
    pages = extract_pages(path)
    assert [p.page for p in pages] == [1, 2, 3]
    assert all(isinstance(p, Page) and p.file_name == "three.pdf" for p in pages)
    for page, marker in zip(pages, ["Alpha", "Bravo", "Charlie"]):
        assert marker in page.text


def test_extract_strips_nul_and_collapses_spaces(tmp_pdf_factory, monkeypatch):
    path = tmp_pdf_factory("nul.pdf", ["placeholder"])
    monkeypatch.setattr(pypdf.PageObject, "extract_text", lambda self, *a, **k: "a\x00b    c")
    pages = extract_pages(path)
    assert pages[0].text == "ab c"


def test_extract_keeps_paragraph_breaks(tmp_pdf_factory, monkeypatch):
    path = tmp_pdf_factory("para.pdf", ["placeholder"])
    monkeypatch.setattr(
        pypdf.PageObject, "extract_text", lambda self, *a, **k: "First \t para.\n \n\n\nSecond\tpara.  "
    )
    assert extract_pages(path)[0].text == "First para.\n\nSecond para."


def test_extract_blank_page_returns_empty_text(tmp_pdf_factory):
    path = tmp_pdf_factory("blank.pdf", ["Some text here.", ""])
    pages = extract_pages(path)
    assert len(pages) == 2
    assert pages[1].text == ""
