"""Postgres connection and schema management."""

from urllib.parse import urlsplit, urlunsplit

import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

CONNECT_TIMEOUT_SECONDS = 5


class DatabaseUnavailable(Exception):
    """The database at ``url`` could not be reached."""

    def __init__(self, url: str, reason: str = ""):
        self.url = url
        self.reason = reason
        super().__init__(f"Cannot reach database at {redact_url(url)}")


def redact_url(url: str) -> str:
    """Hide the password in a connection URL."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    if parts.password is None:
        return url
    netloc = parts.netloc.rsplit("@", 1)
    userinfo = netloc[0].split(":", 1)[0] + ":***"
    return urlunsplit(parts._replace(netloc=f"{userinfo}@{netloc[1]}"))


def connect(url: str, schema: str = "public") -> psycopg.Connection:
    """Open an autocommit connection whose ``search_path`` is ``schema, public``.

    Raises ``DatabaseUnavailable`` when the server cannot be reached.
    """
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=CONNECT_TIMEOUT_SECONDS)
    except psycopg.OperationalError as exc:
        raise DatabaseUnavailable(url, str(exc)) from exc
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
    _register_vector(conn)
    return conn


def _register_vector(conn: psycopg.Connection) -> bool:
    """Register the pgvector type adapters; ``False`` if the extension is missing."""
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        return False
    # Keep scanning the HNSW index when filters remove candidates (pgvector >= 0.8).
    try:
        conn.execute("SET hnsw.iterative_scan = strict_order")
    except psycopg.Error:
        pass
    return True


class EmbeddingDimensionMismatch(ValueError):
    """The schema's stored vectors have a different length than the embedding model makes."""

    def __init__(self, schema: str, stored: int, dim: int):
        self.schema, self.stored, self.dim = schema, stored, dim
        super().__init__(
            f"Schema {schema!r} holds {stored}-dimensional embeddings, but the embedding model"
            f" makes {dim}-dimensional ones. Use another RAG_DB_SCHEMA and ingest again,"
            " or switch RAG_EMBED_MODEL back."
        )


def embedding_dimension(conn: psycopg.Connection, schema: str) -> int | None:
    """Length of the vectors in ``schema.chunks``, or ``None`` if the table does not exist."""
    row = conn.execute(
        """SELECT a.atttypmod FROM pg_attribute a
           JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = %s AND c.relname = 'chunks' AND a.attname = 'embedding'""",
        (schema,),
    ).fetchone()
    return None if row is None else int(row[0])


def init_schema(conn: psycopg.Connection, schema: str, dim: int = 384) -> None:
    """Create the extension, schema, tables and index if they do not exist.

    ``dim`` is the embedding length. Raises ``EmbeddingDimensionMismatch`` if the
    schema already holds vectors of another length.
    """
    stored = embedding_dimension(conn, schema)
    if stored is not None and stored != dim:
        raise EmbeddingDimensionMismatch(schema, stored, dim)
    s = sql.Identifier(schema)
    statements = [
        sql.SQL("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public"),
        sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(s),
        sql.SQL(
            """CREATE TABLE IF NOT EXISTS {}.documents (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                file_name text NOT NULL,
                file_hash text NOT NULL UNIQUE,
                page_count integer NOT NULL,
                ingested_at timestamptz NOT NULL DEFAULT now()
            )"""
        ).format(s),
        sql.SQL(
            """CREATE TABLE IF NOT EXISTS {}.chunks (
                id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                document_id bigint NOT NULL REFERENCES {}.documents(id) ON DELETE CASCADE,
                page integer NOT NULL,
                chunk_index integer NOT NULL,
                text text NOT NULL,
                embedding public.vector({}) NOT NULL,
                injection_score real NULL
            )"""
        ).format(s, s, sql.SQL(str(int(dim)))),
        sql.SQL("CREATE INDEX IF NOT EXISTS documents_file_name_idx ON {}.documents (file_name)").format(s),
        sql.SQL("CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON {}.chunks (document_id)").format(s),
        sql.SQL(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON {}.chunks "
            "USING hnsw (embedding public.vector_cosine_ops)"
        ).format(s),
        # Full-text column for keyword search; ADD ... IF NOT EXISTS also upgrades
        # tables created before it existed (a stored generated column backfills).
        sql.SQL(
            "ALTER TABLE {}.chunks ADD COLUMN IF NOT EXISTS tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', text)) STORED"
        ).format(s),
        sql.SQL("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON {}.chunks USING gin (tsv)").format(s),
    ]
    with conn.transaction():
        for statement in statements:
            conn.execute(statement)
    _register_vector(conn)


def drop_schema(conn: psycopg.Connection, schema: str) -> None:
    """Drop ``schema`` and everything in it. Refuses to drop ``public``."""
    if schema == "public":
        raise ValueError("refusing to drop the public schema")
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
