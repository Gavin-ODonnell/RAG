import random

from pdfrag.chunking import chunk_pages
from pdfrag.models import Page

SIZE = 1500
OVERLAP = 225

WORDS = "the quick brown fox jumps over a lazy dog while river stones glitter under pale moonlight".split()


def prose(n_chars: int, marker: str, seed: int = 0) -> str:
    """Sentences of ordinary words, each containing ``marker``, about ``n_chars`` long."""
    rng = random.Random(seed)
    sentences = []
    total = 0
    while total < n_chars:
        words = [rng.choice(WORDS) for _ in range(rng.randint(6, 14))]
        words.insert(rng.randint(0, len(words)), marker)
        sentence = " ".join(words).capitalize() + "."
        sentences.append(sentence)
        total += len(sentence) + 1
    return " ".join(sentences)[:n_chars].rstrip()


def test_chunks_never_cross_pages():
    pages = [Page("a.pdf", 1, prose(4000, "pageone", 1)), Page("a.pdf", 2, prose(4000, "pagetwo", 2))]
    chunks = chunk_pages(pages, SIZE, OVERLAP)
    assert len(chunks) >= 4
    for chunk in chunks:
        assert not ("pageone" in chunk.text and "pagetwo" in chunk.text)
        expected_marker = "pageone" if chunk.page == 1 else "pagetwo"
        assert expected_marker in chunk.text
    page_numbers = [c.page for c in chunks]
    assert page_numbers == sorted(page_numbers)
    assert set(page_numbers) == {1, 2}


def test_chunk_size_respected():
    text = "\n\n".join(prose(n, "word", seed) for seed, n in enumerate([300, 2600, 900, 1499, 1501, 50]))
    chunks = chunk_pages([Page("a.pdf", 1, text)], SIZE, OVERLAP)
    assert chunks
    assert all(len(c.text) <= SIZE for c in chunks)


def test_overlap():
    chunks = chunk_pages([Page("a.pdf", 1, prose(6000, "word", 3))], SIZE, OVERLAP)
    assert len(chunks) >= 4
    for prev, nxt in zip(chunks, chunks[1:]):
        tail = prev.text[-(OVERLAP // 2):]
        assert tail in nxt.text[: OVERLAP + len(tail)]


def test_short_page_single_chunk():
    chunks = chunk_pages([Page("a.pdf", 4, "A short page.")], SIZE, OVERLAP)
    assert chunks == [chunks[0]]
    assert chunks[0].text == "A short page."
    assert chunks[0].page == 4 and chunks[0].file_name == "a.pdf"


def test_blank_page_no_chunks():
    assert chunk_pages([Page("a.pdf", 1, ""), Page("a.pdf", 2, "  \n\n ")], SIZE, OVERLAP) == []


def test_chunk_index_is_sequential_across_document():
    pages = [
        Page("a.pdf", 1, prose(3500, "one", 4)),
        Page("a.pdf", 2, ""),
        Page("a.pdf", 3, "Tiny."),
        Page("a.pdf", 4, prose(3500, "four", 5)),
    ]
    chunks = chunk_pages(pages, SIZE, OVERLAP)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_unbreakable_long_token():
    text = "x" * 4000
    chunks = chunk_pages([Page("a.pdf", 1, text)], SIZE, OVERLAP)
    assert len(chunks) >= 3
    assert all(len(c.text) <= SIZE for c in chunks)
    assert all(set(c.text.replace(" ", "")) == {"x"} for c in chunks)
    assert sum(len(c.text.replace(" ", "")) for c in chunks) >= len(text)


def test_paragraphs_are_packed_together():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = chunk_pages([Page("a.pdf", 1, text)], SIZE, OVERLAP)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_list_without_sentence_ends_is_cut_between_lines():
    # A long list with no periods is one "sentence"; cuts must fall between its
    # lines so no item is split across chunks.
    items = [f"o PR.DS-{i:02d}: Records of item {i} are created, protected, maintained, and tested" for i in range(40)]
    page = Page("a.pdf", 1, "\n".join(items))
    chunks = chunk_pages([page], 600, 50)
    assert len(chunks) > 3
    for item in items:
        assert any(item in c.text for c in chunks), item
    for chunk in chunks:
        assert chunk.text.endswith("tested")


def test_merge_chunks_rebuilds_page_text_without_overlap():
    from pdfrag.chunking import merge_chunks

    text = prose(5000, "marker", 3) + "\n\n" + "\n".join(f"o ID-{i}: item {i} is listed here" for i in range(60))
    chunks = chunk_pages([Page("a.pdf", 1, text)], 600, 80)
    assert len(chunks) > 5
    merged = merge_chunks([c.text for c in chunks])
    assert " ".join(merged.split()) == " ".join(text.split())


def test_merge_chunks_keeps_text_that_does_not_overlap():
    from pdfrag.chunking import merge_chunks

    assert merge_chunks(["First part ends here.", "Second part starts here."]) == (
        "First part ends here.\nSecond part starts here."
    )
    assert merge_chunks(["the end of the"]) == "the end of the"
    assert merge_chunks([]) == ""
