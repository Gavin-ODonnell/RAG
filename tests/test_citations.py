from pdfrag.citations import (
    CitationFilter,
    drop_invalid_citations,
    parse_citation_numbers,
    resolve_citations,
    strip_think,
)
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


def filter_stream(tokens: list[str], n_sources: int) -> str:
    f = CitationFilter(n_sources)
    return "".join(f.feed(t) for t in tokens) + f.flush()


def test_filter_drops_out_of_range_markers():
    assert drop_invalid_citations("Lava erupts [1] and flows [7].", 2) == "Lava erupts [1] and flows."
    assert drop_invalid_citations("A [9] then B [0] then C [2].", 2) == "A then B then C [2]."


def test_filter_keeps_valid_part_of_a_list_or_range():
    assert drop_invalid_citations("A [1, 9].", 3) == "A [1]."
    assert drop_invalid_citations("A [2-5].", 3) == "A [2, 3]."
    assert drop_invalid_citations("A [1, 3-4].", 5) == "A [1, 3-4]."


def test_filter_leaves_non_citation_brackets_alone():
    text = "array[i] and [a, b] and [1.5] and [ and [[2]] end"
    assert drop_invalid_citations(text, 2) == text


def test_filter_unclosed_marker_is_released_on_flush():
    assert drop_invalid_citations("trailing [12", 2) == "trailing [12"
    assert drop_invalid_citations("spaces   ", 2) == "spaces   "


def test_filter_is_independent_of_token_boundaries():
    text = "X is Y [1] and Z [7]. See [1, 9] or [3-4]; list[x] [ 2 ]\n[8] done"
    expected = drop_invalid_citations(text, 2)
    assert expected == "X is Y [1] and Z. See [1] or; list[x] [ 2 ]\n done"
    assert filter_stream(list(text), 2) == expected
    assert filter_stream([text[:8], text[8:21], text[21:40], text[40:]], 2) == expected


def test_filter_holds_back_only_possible_markers():
    f = CitationFilter(2)
    assert f.feed("Lava") == "Lava"
    assert f.feed(" [") == ""
    assert f.feed("1") == ""
    assert f.feed("] erupts") == " [1] erupts"
