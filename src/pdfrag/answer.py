"""Question answering: retrieve, prompt, generate, check citations."""

from collections.abc import Callable
from dataclasses import dataclass

import psycopg

from pdfrag import store
from pdfrag.citations import CitationFilter, resolve_citations, strip_think
from pdfrag.config import Settings
from pdfrag.embed import Embedder
from pdfrag.llm import Generator
from pdfrag.models import Citation, Hit
from pdfrag.prompt import NOT_FOUND, build_messages


@dataclass
class Answer:
    """A generated answer.

    ``hits`` are the context blocks given to the model, in prompt order, so
    citation ``[n]`` refers to ``hits[n - 1]``. ``supported`` is true when the
    answer has at least one valid citation.
    """

    question: str
    text: str
    citations: list[Citation]
    invalid_citations: list[int]
    hits: list[Hit]
    not_found: bool
    supported: bool


def answer_question(
    question: str,
    conn: psycopg.Connection,
    embedder: Embedder,
    generator: Generator,
    settings: Settings,
    file_name: str | None = None,
    include_flagged: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> Answer:
    """Answer ``question`` from the ingested documents.

    When no chunk reaches ``settings.min_similarity`` the generator is not
    called and the answer is ``NOT_FOUND``. Chunks flagged as prompt injection
    are left out of retrieval unless ``include_flagged`` is set. ``on_token``
    receives the streamed answer as it arrives, with citation numbers that name
    no retrieved chunk already removed; ``text`` is the same filtered answer and
    ``invalid_citations`` lists the numbers that were removed.
    """
    max_injection = None if include_flagged else settings.injection_threshold
    candidates = store.search(
        conn, embedder.embed_query(question), settings.top_k, file_name, max_injection
    )
    hits = [h for h in candidates if h.similarity >= settings.min_similarity]
    if not hits:
        return Answer(question, NOT_FOUND, [], [], [], not_found=True, supported=False)

    raw: list[str] = []
    shown: list[str] = []
    citation_filter = CitationFilter(len(hits))

    def emit(fragment: str) -> None:
        if fragment:
            shown.append(fragment)
            if on_token is not None:
                on_token(fragment)

    for token in generator.stream(build_messages(question, hits)):
        raw.append(token)
        emit(citation_filter.feed(token))
    emit(citation_filter.flush())
    text = strip_think("".join(shown))

    if text.startswith(NOT_FOUND):
        return Answer(question, text, [], [], hits, not_found=True, supported=False)
    citations, invalid = resolve_citations(strip_think("".join(raw)), hits)
    return Answer(question, text, citations, invalid, hits, not_found=False, supported=bool(citations))
