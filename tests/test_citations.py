from pdfrag.citations import parse_citation_numbers, resolve_citations, strip_think
from pdfrag.models import Citation, Hit


def make_hits(*sources: tuple[str, int]) -> list[Hit]:
    return [
        Hit(chunk_id=i + 1, file_name=f, page=p, text=f"text {i}", similarity=0.9)
        for i, (f, p) in enumerate(sources)
    ]


def test_parse_forms():
    assert parse_citation_numbers("a [2] b [1, 3] c [4][5] d [6-7]") == [2, 1, 3, 4, 5, 6, 7]
    assert parse_citation_numbers("[2] again [2]") == [2]
    assert parse_citation_numbers("no cites") == []
    assert parse_citation_numbers("[0] [x]") == [0]


def test_parse_mixed_list_and_range_and_dashes():
    assert parse_citation_numbers("see [1, 3-4] and [5\u20136]") == [1, 3, 4, 5, 6]
    assert parse_citation_numbers("[3-1]") == [1, 2, 3]


def test_parse_ignores_non_citation_brackets():
    assert parse_citation_numbers("array[i] and [a, b] and [1.5]") == []


def test_resolve_drops_out_of_range():
    hits = make_hits(("a.pdf", 3), ("b.pdf", 7))
    valid, invalid = resolve_citations("x [1] y [9]", hits)
    assert valid == [Citation(1, "a.pdf", 3)]
    assert invalid == [9]


def test_resolve_zero_is_invalid_and_order_kept():
    hits = make_hits(("a.pdf", 3), ("b.pdf", 7))
    valid, invalid = resolve_citations("[2] then [0] then [1]", hits)
    assert valid == [Citation(2, "b.pdf", 7), Citation(1, "a.pdf", 3)]
    assert invalid == [0]


def test_resolve_no_hits():
    assert resolve_citations("claim [1]", []) == ([], [1])


def test_citation_label():
    assert Citation(1, "file.pdf", 12).label == "file.pdf p.12"


def test_strip_think():
    assert strip_think("<think>\n\n</think>\n\nAnswer") == "Answer"
    assert strip_think("<think>reasoning [3]</think>Answer [1]") == "Answer [1]"
    assert strip_think("<think></think>A <think>more\nlines</think>B") == "A B"
    assert strip_think("Plain answer.") == "Plain answer."
