"""Builds the real components from settings.

The CLI, the web app and the evaluation runner get their models and database
connection from here, so tests can swap any of them for stubs.
"""

import psycopg

from pdfrag import db
from pdfrag.config import Settings
from pdfrag.embed import BgeEmbedder, Embedder
from pdfrag.ingest import InjectionScanner
from pdfrag.injection import DebertaScanner
from pdfrag.llm import Generator, OllamaGenerator


def make_embedder(settings: Settings) -> Embedder:
    return BgeEmbedder(settings.embed_model, device=settings.embed_device)


def make_generator(settings: Settings) -> Generator:
    return OllamaGenerator(settings.llm_model, settings.llm_temperature, settings.llm_context)


def make_scanner(settings: Settings) -> InjectionScanner | None:
    return DebertaScanner(settings.injection_model)


def open_db(settings: Settings, schema: str | None = None, dim: int = 384) -> psycopg.Connection:
    """Connect to the database and make sure the schema exists.

    ``schema`` defaults to ``settings.db_schema``; ``dim`` is the embedding
    model's vector length. Raises ``DatabaseUnavailable``, or
    ``EmbeddingDimensionMismatch`` if the schema was built with another model.
    """
    schema = schema or settings.db_schema
    conn = db.connect(settings.database_url, schema)
    try:
        db.init_schema(conn, schema, dim)
    except BaseException:
        conn.close()
        raise
    return conn
