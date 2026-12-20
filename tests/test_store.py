import numpy as np
import pytest

from pdfrag import db, store
from pdfrag.models import Chunk, Hit

pytestmark = pytest.mark.db

DIM = 384


def one_hot(i: int) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v


def make_chunks(file_name: str, texts: list[str]) -> list[Chunk]:
    return [Chunk(file_name, page=i + 1, chunk_index=i, text=t) for i, t in enumerate(texts)]


def add(conn, file_name, file_hash, texts, dims, scores=None) -> int:
    embeddings = np.stack([one_hot(d) for d in dims])
    return store.replace_document(
        conn, file_name, file_hash, len(texts), make_chunks(file_name, texts), embeddings, scores
    )


def test_init_schema_idempotent(db_conn):
    db.init_schema(db_conn, "rag_test")
    db.init_schema(db_conn, "rag_test")
    assert store.list_files(db_conn) == []


def test_search_returns_nearest_first(db_conn):
    add(db_conn, "a.pdf", "h1", ["zero", "one", "two"], [0, 1, 2])
    hits = store.search(db_conn, one_hot(2), k=3)
    assert len(hits) == 3
    assert isinstance(hits[0], Hit)
    assert hits[0].text == "two" and hits[0].page == 3 and hits[0].file_name == "a.pdf"
    assert hits[0].similarity == pytest.approx(1.0, abs=1e-5)
    assert hits[1].similarity == pytest.approx(0.0, abs=1e-5)


def test_search_orders_by_distance(db_conn):
    add(db_conn, "a.pdf", "h1", ["zero", "one", "two"], [0, 1, 2])
    query = np.zeros(DIM, dtype=np.float32)
    query[0], query[1], query[2] = 0.2, 0.9, 0.5
    hits = store.search(db_conn, query / np.linalg.norm(query), k=3)
    assert [h.text for h in hits] == ["one", "two", "zero"]
    sims = [h.similarity for h in hits]
    assert sims == sorted(sims, reverse=True)


def test_search_respects_k(db_conn):
    add(db_conn, "a.pdf", "h1", ["zero", "one", "two"], [0, 1, 2])
    assert len(store.search(db_conn, one_hot(0), k=2)) == 2


def test_search_file_filter(db_conn):
    add(db_conn, "a.pdf", "h1", ["a zero", "a one"], [0, 1])
    add(db_conn, "b.pdf", "h2", ["b zero", "b one"], [0, 1])
    hits = store.search(db_conn, one_hot(0), k=5, file_name="b.pdf")
    assert len(hits) == 2
    assert all(h.file_name == "b.pdf" for h in hits)
    assert hits[0].text == "b zero"


def test_search_excludes_flagged_when_max_injection_set(db_conn):
    add(db_conn, "a.pdf", "h1", ["safe", "evil"], [0, 1], scores=[0.1, 0.95])
    hits = store.search(db_conn, one_hot(1), k=5, max_injection=0.9)
    assert [h.text for h in hits] == ["safe"]
    unfiltered = store.search(db_conn, one_hot(1), k=5)
    assert [h.text for h in unfiltered] == ["evil", "safe"]


def test_search_keeps_unscored_chunks_with_max_injection(db_conn):
    add(db_conn, "a.pdf", "h1", ["plain"], [0], scores=None)
    assert [h.text for h in store.search(db_conn, one_hot(0), k=5, max_injection=0.9)] == ["plain"]


def test_replace_document_same_name_replaces(db_conn):
    first = add(db_conn, "a.pdf", "old-hash", ["old text"], [0])
    second = add(db_conn, "a.pdf", "new-hash", ["new text"], [0])
    assert first != second
    assert store.list_files(db_conn) == ["a.pdf"]
    texts = [h.text for h in store.search(db_conn, one_hot(0), k=5)]
    assert texts == ["new text"]
    assert store.find_document(db_conn, "old-hash") is None


def test_replace_document_rejects_mismatched_lengths(db_conn):
    with pytest.raises(ValueError):
        store.replace_document(
            db_conn, "a.pdf", "h", 1, make_chunks("a.pdf", ["x", "y"]), np.stack([one_hot(0)]), None
        )
    assert store.list_files(db_conn) == []


def test_find_document_by_hash(db_conn):
    doc_id = add(db_conn, "a.pdf", "abc123", ["text"], [0])
    assert store.find_document(db_conn, "abc123") == doc_id
    assert store.find_document(db_conn, "missing") is None


def test_list_files_sorted(db_conn):
    add(db_conn, "c.pdf", "h3", ["c"], [0])
    add(db_conn, "a.pdf", "h1", ["a"], [1])
    add(db_conn, "b.pdf", "h2", ["b"], [2])
    assert store.list_files(db_conn) == ["a.pdf", "b.pdf", "c.pdf"]


def test_flagged_chunks(db_conn):
    add(db_conn, "a.pdf", "h1", ["p1", "p2", "p3"], [0, 1, 2], scores=[0.2, 0.97, 0.9])
    add(db_conn, "b.pdf", "h2", ["other"], [0], scores=[0.99])
    flagged = store.flagged_chunks(db_conn, "a.pdf", 0.9)
    assert [page for page, _ in flagged] == [2, 3]
    assert flagged[0][1] == pytest.approx(0.97, abs=1e-6)


def test_drop_schema_refuses_public(db_conn):
    with pytest.raises(ValueError):
        db.drop_schema(db_conn, "public")


def test_connect_unreachable_raises_database_unavailable():
    with pytest.raises(db.DatabaseUnavailable):
        db.connect("postgresql://rag:rag@127.0.0.1:1/rag")


def test_search_excludes_score_equal_to_threshold(db_conn):
    add(db_conn, "a.pdf", "h1", ["safe", "edge"], [0, 1], scores=[0.1, 0.9])
    hits = store.search(db_conn, one_hot(1), k=5, max_injection=0.9)
    assert [h.text for h in hits] == ["safe"]


def blend(i: int, j: int, wi: float) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i], v[j] = wi, (1 - wi * wi) ** 0.5
    return v


COMMON = [
    "The framework describes outcomes for managing cybersecurity risk.",
    "Each outcome in the framework is a cybersecurity result.",
    "Organizations use the framework to manage cybersecurity risk.",
]


def test_keyword_search_weights_rare_terms_by_idf(db_conn):
    # Words in most chunks carry little weight; the identifier in one chunk carries a lot,
    # so the chunk with only the identifier beats chunks matching three common words.
    filler = [f"Section {i}: the framework describes outcomes for cybersecurity risk." for i in range(12)]
    texts = filler + ["ZX.9-42: Suppliers are known and prioritized by criticality."]
    add(db_conn, "a.pdf", "h1", texts, list(range(len(texts))))
    ranked = store.keyword_search(db_conn, "What outcome does framework subcategory ZX.9-42 describe?", n=10)
    ids_to_text = {h.chunk_id: h.text for h in store.search(db_conn, one_hot(0), k=10)}
    assert ids_to_text[ranked[0][0]].startswith("ZX.9-42")
    assert [score for _, score in ranked] == sorted((score for _, score in ranked), reverse=True)


def test_keyword_search_no_terms_returns_empty(db_conn):
    add(db_conn, "a.pdf", "h1", COMMON, [0, 1, 2])
    assert store.keyword_search(db_conn, "the of and?", n=10) == []
    assert store.keyword_search(db_conn, "photosynthesis", n=10) == []


def test_hybrid_search_lifts_exact_identifier_match(db_conn):
    # Vector-wise the identifier chunk is only third; its rare keyword lifts it to first.
    texts = COMMON + ["ZX.9-42: Suppliers are known and prioritized by criticality."]
    add(db_conn, "a.pdf", "h1", texts, [0, 1, 2, 3])
    query = blend(0, 3, 0.8)  # closest to chunk 0, then chunk 3
    question = "What does subcategory ZX.9-42 say?"
    assert store.search(db_conn, query, k=1)[0].text == COMMON[0]
    hits = store.hybrid_search(db_conn, query, question, k=2)
    assert hits[0].text.startswith("ZX.9-42")
    assert hits[0].similarity == pytest.approx(0.6, abs=1e-3)  # cosine similarity, not the fused score


def test_hybrid_search_applies_filters(db_conn):
    add(db_conn, "a.pdf", "h1", ["ZX.9-42 is here."], [0], scores=[0.99])
    add(db_conn, "b.pdf", "h2", ["ZX.9-42 is also here."], [1], scores=[0.01])
    hits = store.hybrid_search(db_conn, one_hot(0), "ZX.9-42", k=5, max_injection=0.9)
    assert [h.file_name for h in hits] == ["b.pdf"]
    hits = store.hybrid_search(db_conn, one_hot(0), "ZX.9-42", k=5, file_name="a.pdf")
    assert [h.file_name for h in hits] == ["a.pdf"]


def test_keyword_search_matches_split_identifiers_as_phrases(db_conn):
    # 'zz.qq' and '-04' each appear in many chunks; only one has them adjacent.
    filler = [f"ZZ.QQ-0{i} and item -04 of list {i} cover suppliers." for i in range(1, 4)]
    filler += [f"Other ZZ.QQ entries -04 notes {i}." for i in range(6)]
    target = "ZZ.QQ-04: Suppliers are known and prioritized by criticality."
    texts = filler + [target]
    add(db_conn, "a.pdf", "h1", texts, list(range(len(texts))))
    ranked = store.keyword_search(db_conn, "What does ZZ.QQ-04 describe?", n=3)
    by_id = {h.chunk_id: h.text for h in store.search(db_conn, one_hot(0), k=len(texts))}
    assert by_id[ranked[0][0]] == target
