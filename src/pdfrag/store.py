"""Document and chunk storage plus vector search.

Table names are resolved through the connection's ``search_path`` (see ``db.connect``).
"""

import numpy as np
import psycopg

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
    conditions = []
    params: dict[str, object] = {"query": np.asarray(query, dtype=np.float32), "k": k}
    if file_name is not None:
        conditions.append("d.file_name = %(file_name)s")
        params["file_name"] = file_name
    if max_injection is not None:
        conditions.append("(c.injection_score IS NULL OR c.injection_score < %(max_injection)s::real)")
        params["max_injection"] = max_injection
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    rows = conn.execute(
        f"""SELECT c.id, d.file_name, c.page, c.text, 1 - (c.embedding <=> %(query)s) AS similarity
            FROM chunks c JOIN documents d ON d.id = c.document_id
            {where}
            ORDER BY c.embedding <=> %(query)s
            LIMIT %(k)s""",
        params,
    ).fetchall()
    return [Hit(chunk_id=r[0], file_name=r[1], page=r[2], text=r[3], similarity=float(r[4])) for r in rows]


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
