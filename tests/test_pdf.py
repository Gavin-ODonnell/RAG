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


def _pages(texts):
    from pdfrag.models import Page

    return [Page("doc.pdf", i + 1, t) for i, t in enumerate(texts)]


def test_strip_repeated_lines_removes_headers_and_page_numbers():
    from pdfrag.pdf import strip_repeated_lines

    pages = _pages(
        [f"ACME REPORT 2024\nThis report is free at example.org\n{n}\nUnique body text {n}." for n in ("iv", "v", "1", "2")]
    )
    out = strip_repeated_lines(pages)
    for page in out:
        assert "ACME REPORT" not in page.text and "example.org" not in page.text
        assert page.text.strip().startswith("Unique body text")
        assert page.text.strip().splitlines() == [page.text.strip()]  # page number line gone


def test_strip_repeated_lines_keeps_short_documents_and_unique_lines():
    from pdfrag.pdf import strip_repeated_lines

    two = _pages(["Header\nbody one", "Header\nbody two"])
    assert strip_repeated_lines(two) == two
    pages = _pages(["Header\nalpha", "Header\nbeta", "Header\ngamma", "other\ndelta"])
    out = strip_repeated_lines(pages)
    assert [p.text.strip() for p in out] == ["alpha", "beta", "gamma", "other\ndelta"]
