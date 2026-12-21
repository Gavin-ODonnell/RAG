"""Document and chunk storage plus vector, keyword and hybrid search.

Table names are resolved through the connection's ``search_path`` (see ``db.connect``).
"""

import re

import numpy as np
import psycopg

from pdfrag.chunking import merge_chunks
from pdfrag.models import Chunk, Hit


def find_document(conn: psycopg.Connection, file_hash: str) -> int | None:
    """Return the id of the document with this content hash, if any."""
    row = conn.execute("SELECT id FROM documents WHERE file_hash = %s", (file_hash,)).fetchone()
    return row[0] if row else None


def document_name(conn: psycopg.Connection, file_hash: str) -> str | None:
    """Return the file name stored for this content hash, if any."""
    row = conn.execute("SELECT file_name FROM documents WHERE file_hash = %s", (file_hash,)).fetchone()
    return row[0] if row else None


def replace_document(
    conn: psycopg.Connection,
    file_name: str,
    file_hash: str,
    page_count: int,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    injection_scores: list[float] | None,
) -> int:
    """Store a document and its chunks, replacing any document with the same name.

    Runs in one transaction. Returns the new document id.
    """
    if len(embeddings) != len(chunks):
        raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
    if injection_scores is not None and len(injection_scores) != len(chunks):
        raise ValueError(f"{len(chunks)} chunks but {len(injection_scores)} injection scores")

    scores: list[float | None] = (
        [float(s) for s in injection_scores] if injection_scores is not None else [None] * len(chunks)
    )
    with conn.transaction():
        conn.execute("DELETE FROM documents WHERE file_name = %s", (file_name,))
        row = conn.execute(
            "INSERT INTO documents (file_name, file_hash, page_count) VALUES (%s, %s, %s) RETURNING id",
            (file_name, file_hash, page_count),
        ).fetchone()
        document_id = row[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, page, chunk_index, text, embedding, injection_score) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (document_id, c.page, c.chunk_index, c.text, np.asarray(e, dtype=np.float32), s)
                    for c, e, s in zip(chunks, embeddings, scores)
                ],
            )
    return document_id


def search(
    conn: psycopg.Connection,
    query: np.ndarray,
    k: int,
    file_name: str | None = None,
    max_injection: float | None = None,
) -> list[Hit]:
    """Return the ``k`` chunks nearest to ``query`` by cosine distance, nearest first.

    ``file_name`` restricts the search to one document. When ``max_injection`` is
    set, chunks whose injection score is at or above it are excluded.
    """
    where, params = _filters(file_name, max_injection)
    params.update(query=np.asarray(query, dtype=np.float32), k=k)
    rows = conn.execute(
        f"""SELECT c.id, d.file_name, c.page, c.text, 1 - (c.embedding <=> %(query)s) AS similarity
            FROM chunks c JOIN documents d ON d.id = c.document_id
            {where}
            ORDER BY c.embedding <=> %(query)s
            LIMIT %(k)s""",
        params,
    ).fetchall()
    return [Hit(chunk_id=r[0], file_name=r[1], page=r[2], text=r[3], similarity=float(r[4])) for r in rows]


# Keyword search scores a chunk by the summed IDF of the query terms it contains
# (BM25's IDF with binary term frequency). Rare terms such as identifiers
# ("PW.4.1") then outweigh words that appear in every chunk. Postgres splits
# some identifiers ("GV.SC-04" -> 'gv.sc', '-04'), and each half is common, so
# identifier-like tokens from the question are also matched as exact phrases.
_IDENTIFIER = re.compile(r"\w+(?:[.\-]\w+|\(\w+\))+")

_KEYWORD_SQL = """
WITH terms AS (
    SELECT quote_literal(lexeme)::tsquery AS q FROM unnest(to_tsvector('english', %(text)s))
    UNION
    SELECT phraseto_tsquery('english', code) FROM unnest(%(codes)s::text[]) AS code
),
scope AS (
    SELECT c.id, c.tsv FROM chunks c JOIN documents d ON d.id = c.document_id {where}
),
total AS (SELECT count(*)::float8 AS n FROM scope),
weights AS (
    SELECT t.q, ln(1 + (total.n - df.n + 0.5) / (df.n + 0.5)) AS idf
    FROM terms t
    CROSS JOIN total
    CROSS JOIN LATERAL (SELECT count(*)::float8 AS n FROM scope s WHERE s.tsv @@ t.q) df
    WHERE df.n > 0 AND numnode(t.q) > 0
)
SELECT s.id, sum(w.idf) AS score
FROM scope s JOIN weights w ON s.tsv @@ w.q
GROUP BY s.id
ORDER BY score DESC, s.id
LIMIT %(n)s
"""


def keyword_search(
    conn: psycopg.Connection,
    text: str,
    n: int,
    file_name: str | None = None,
    max_injection: float | None = None,
) -> list[tuple[int, float]]:
    """``(chunk_id, score)`` for up to ``n`` chunks sharing terms with ``text``, best first.

    Terms are Postgres ``english`` lexemes (stemmed, stop words removed). Filters
    match ``search``.
    """
    where, params = _filters(file_name, max_injection)
    codes = sorted({m for m in _IDENTIFIER.findall(text) if any(ch.isdigit() for ch in m)})
    params.update(text=text, n=n, codes=codes)
    rows = conn.execute(_KEYWORD_SQL.format(where=where), params).fetchall()
    return [(r[0], float(r[1])) for r in rows]


_IDENTIFIER_SQL = """
WITH scope AS (
    SELECT c.id, c.tsv FROM chunks c JOIN documents d ON d.id = c.document_id {where}
)
SELECT s.id, count(*) AS n
FROM scope s JOIN unnest(%(codes)s::text[]) AS code ON s.tsv @@ phraseto_tsquery('english', code)
GROUP BY s.id
ORDER BY n DESC, s.id
LIMIT %(n)s
"""


def question_identifiers(text: str) -> list[str]:
    """Identifier-like tokens in ``text`` that mix letters and digits (``PW.4.1``, ``4e(ix)``).

    Plain numbers such as ``2.0`` are not identifiers: they name versions and
    sections throughout a document and say little about which passage is meant.
    """
    found = {
        m for m in _IDENTIFIER.findall(text)
        if any(ch.isdigit() for ch in m) and any(ch.isalpha() for ch in m)
    }
    return sorted(found)


def identifier_matches(
    conn: psycopg.Connection,
    codes: list[str],
    n: int,
    file_name: str | None = None,
    max_injection: float | None = None,
) -> dict[int, int]:
    """``{chunk_id: number of codes it contains}`` for up to ``n`` chunks containing any of ``codes``."""
    if not codes:
        return {}
    where, params = _filters(file_name, max_injection)
    params.update(codes=codes, n=n)
    return {r[0]: r[1] for r in conn.execute(_IDENTIFIER_SQL.format(where=where), params).fetchall()}


def hybrid_search(
    conn: psycopg.Connection,
    query: np.ndarray,
    text: str,
    k: int,
    file_name: str | None = None,
    max_injection: float | None = None,
    candidates: int = 50,
    rrf_k: int = 60,
) -> list[Hit]:
    """Vector and keyword search merged by reciprocal rank fusion, best first.

    Each channel returns its top ``candidates``; a chunk scores
    ``1 / (rrf_k + rank)`` per channel it appears in. Fusion uses ranks only, so
    the two channels' incomparable scores never need calibrating. Chunks that
    contain identifiers named in ``text`` (see ``question_identifiers``) come
    first, most identifiers first: a question about "PW.4.1" is about the
    passages that say "PW.4.1", however their wording compares. ``Hit.similarity``
    stays the cosine similarity to ``query``.
    """
    vector_hits = search(conn, query, candidates, file_name, max_injection)
    keyword_ranked = keyword_search(conn, text, candidates, file_name, max_injection)
    fused: dict[int, float] = {}
    for rank, hit in enumerate(vector_hits, start=1):
        fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    for rank, (chunk_id, _) in enumerate(keyword_ranked, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    pinned = identifier_matches(conn, question_identifiers(text), candidates, file_name, max_injection)
    ranked = set(fused) | set(pinned)
    best = sorted(ranked, key=lambda cid: (-pinned.get(cid, 0), -fused.get(cid, 0.0), cid))[:k]
    hits = {h.chunk_id: h for h in vector_hits}
    missing = [cid for cid in best if cid not in hits]
    hits.update({h.chunk_id: h for h in _hits_by_id(conn, missing, query)})
    return [hits[cid] for cid in best]


def page_context(
    conn: psycopg.Connection, hits: list[Hit], max_injection: float | None = None
) -> list[Hit]:
    """One context block per page that ``hits`` came from, in order of first appearance.

    A block's text is the page rebuilt from its chunks (overlaps removed), so a
    passage split across chunks reads whole; chunks at or above
    ``max_injection`` are left out as in ``search``. A block keeps the first
    hit's ``chunk_id`` and the best similarity among the page's hits.
    """
    pages: dict[tuple[str, int], Hit] = {}
    for hit in hits:
        key = (hit.file_name, hit.page)
        best = pages.get(key)
        if best is None or hit.similarity > best.similarity:
            pages[key] = Hit(best.chunk_id if best else hit.chunk_id, hit.file_name, hit.page, "", hit.similarity)
    if not pages:
        return []
    where, params = _filters(None, max_injection)
    where = (where + " AND" if where else "WHERE") + " (d.file_name, c.page) IN (SELECT * FROM unnest(%(names)s::text[], %(pages)s::int[]))"
    params.update(names=[k[0] for k in pages], pages=[k[1] for k in pages])
    rows = conn.execute(
        f"""SELECT d.file_name, c.page, c.text FROM chunks c JOIN documents d ON d.id = c.document_id
            {where}
            ORDER BY d.file_name, c.page, c.chunk_index""",
        params,
    ).fetchall()
    texts: dict[tuple[str, int], list[str]] = {}
    for file_name, page, text in rows:
        texts.setdefault((file_name, page), []).append(text)
    return [
        Hit(h.chunk_id, h.file_name, h.page, merge_chunks(texts.get(key, [])), h.similarity)
        for key, h in pages.items()
    ]


def _hits_by_id(conn: psycopg.Connection, ids: list[int], query: np.ndarray) -> list[Hit]:
    if not ids:
        return []
    rows = conn.execute(
        """SELECT c.id, d.file_name, c.page, c.text, 1 - (c.embedding <=> %(query)s) AS similarity
           FROM chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.id = ANY(%(ids)s)""",
        {"query": np.asarray(query, dtype=np.float32), "ids": ids},
    ).fetchall()
    return [Hit(chunk_id=r[0], file_name=r[1], page=r[2], text=r[3], similarity=float(r[4])) for r in rows]


def _filters(file_name: str | None, max_injection: float | None) -> tuple[str, dict[str, object]]:
    """SQL ``WHERE`` clause (over ``chunks c`` and ``documents d``) and its parameters."""
    conditions = []
    params: dict[str, object] = {}
    if file_name is not None:
        conditions.append("d.file_name = %(file_name)s")
        params["file_name"] = file_name
    if max_injection is not None:
        conditions.append("(c.injection_score IS NULL OR c.injection_score < %(max_injection)s::real)")
        params["max_injection"] = max_injection
    return ("WHERE " + " AND ".join(conditions)) if conditions else "", params


def list_files(conn: psycopg.Connection) -> list[str]:
    """Names of all ingested documents, sorted."""
    rows = conn.execute("SELECT DISTINCT file_name FROM documents").fetchall()
    return sorted(r[0] for r in rows)


def flagged_chunks(conn: psycopg.Connection, file_name: str, threshold: float) -> list[tuple[int, float]]:
    """``(page, score)`` for chunks of ``file_name`` scoring at or above ``threshold``."""
    rows = conn.execute(
        """SELECT c.page, c.injection_score
           FROM chunks c JOIN documents d ON d.id = c.document_id
           WHERE d.file_name = %s AND c.injection_score >= %s::real
           ORDER BY c.chunk_index""",
        (file_name, threshold),
    ).fetchall()
    return [(r[0], float(r[1])) for r in rows]
