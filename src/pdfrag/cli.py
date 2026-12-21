"""Command line interface: ``rag ingest``, ``rag ask`` and ``rag eval``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import psycopg

from pdfrag import evaluate, factory, store
from pdfrag.answer import Answer, answer_question
from pdfrag.config import Settings
from pdfrag.db import DatabaseUnavailable, EmbeddingDimensionMismatch, redact_url
from pdfrag.ingest import IngestReport, find_pdfs, ingest_path
from pdfrag.llm import LLMUnavailable
from pdfrag.terminal import safe_for_terminal


class CliError(Exception):
    """An expected failure, reported as one line on stderr with exit code 1."""


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _tolerate_unencodable_output()
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        return _fail(str(exc))
    try:
        return args.handler(args, settings)
    except (CliError, EmbeddingDimensionMismatch) as exc:
        return _fail(str(exc))
    except (DatabaseUnavailable, psycopg.OperationalError, LLMUnavailable) as exc:
        return _fail(service_error_message(exc, settings))
    except KeyboardInterrupt:
        return _fail("Interrupted.", code=130)


def service_error_message(exc: Exception, settings: Settings) -> str:
    """One-line message naming the unavailable service and how to fix it.

    Handles ``DatabaseUnavailable``, ``psycopg.OperationalError`` and
    ``LLMUnavailable``; shared by the CLI and the web app.
    """
    if isinstance(exc, DatabaseUnavailable):
        return f"{exc} - run: docker compose up -d"
    if isinstance(exc, psycopg.OperationalError):
        return (
            f"Lost connection to database at {redact_url(settings.database_url)}"
            " - run: docker compose up -d"
        )
    if isinstance(exc, LLMUnavailable):
        reason = f" ({exc.reason})" if exc.reason else ""
        return (
            f"Cannot reach Ollama or model {exc.model!r}{reason} - is it running?"
            f" Try: ollama pull {exc.model}"
        )
    raise TypeError(f"not a service error: {type(exc).__name__}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag", description="Ask questions about local PDFs, with page citations."
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    ingest = commands.add_parser("ingest", help="ingest a PDF file or a folder of PDFs")
    ingest.add_argument("path", type=Path, help="PDF file, or folder (not searched recursively)")
    ingest.set_defaults(handler=_ingest)

    ask = commands.add_parser("ask", help="answer a question from the ingested PDFs")
    ask.add_argument("question")
    ask.add_argument("--file", metavar="NAME", help="only search this ingested file (e.g. report.pdf)")
    ask.add_argument(
        "--include-flagged",
        action="store_true",
        help="also retrieve chunks flagged as possible prompt injection",
    )
    ask.set_defaults(handler=_ask)

    evaluate = commands.add_parser(
        "eval", help="rebuild the eval schema from the samples and score the question set"
    )
    evaluate.add_argument(
        "--questions", type=Path, default=Path("eval/questions.jsonl"), help="JSON Lines question file"
    )
    evaluate.add_argument("--samples", type=Path, default=Path("samples"), help="folder of sample PDFs")
    evaluate.set_defaults(handler=_eval)
    return parser


def _ingest(args: argparse.Namespace, settings: Settings) -> int:
    try:
        files = find_pdfs(args.path)
    except FileNotFoundError as exc:
        raise CliError(str(exc)) from exc
    if not files:
        raise CliError(f"No PDF files found in {args.path}")

    embedder = factory.make_embedder(settings)
    conn = factory.open_db(settings, dim=embedder.dim)
    try:
        scanner = factory.make_scanner(settings)
        reports = ingest_path(conn, args.path, embedder, settings, scanner)
    finally:
        conn.close()

    for report in reports:
        for line in format_report(report):
            print(safe_for_terminal(line))
    return 1 if all(r.status == "error" for r in reports) else 0


def format_report(report: IngestReport) -> list[str]:
    """Human-readable lines for one ingest report."""
    name = report.file_name
    if report.status == "ingested":
        lines = [f"ingested {name} ({report.chunks} chunks)"]
    elif report.status == "skipped":
        lines = [f"skipped {name} ({report.message or 'unchanged'})"]
    else:
        lines = [f"{report.status} {name}: {report.message}"]
    lines += [f"  flagged p.{page} (score {score:.2f})" for page, score in report.flagged]
    return lines


def _ask(args: argparse.Namespace, settings: Settings) -> int:
    embedder = factory.make_embedder(settings)
    conn = factory.open_db(settings, dim=embedder.dim)
    try:
        files = store.list_files(conn)
        if not files:
            raise CliError("No documents ingested yet. Run: rag ingest <path>")
        if args.file is not None and args.file not in files:
            raise CliError(f"Unknown file {args.file!r}. Ingested files: {', '.join(files)}")

        generator = factory.make_generator(settings)
        streamed: list[str] = []

        def on_token(token: str) -> None:
            streamed.append(token)
            sys.stdout.write(safe_for_terminal(token))
            sys.stdout.flush()

        answer = answer_question(
            args.question,
            conn,
            embedder,
            generator,
            settings,
            file_name=args.file,
            include_flagged=args.include_flagged,
            on_token=on_token,
        )
    finally:
        conn.close()

    if not streamed:
        sys.stdout.write(safe_for_terminal(answer.text))
    print()
    for line in format_sources(answer):
        print(safe_for_terminal(line))
    return 0


def format_sources(answer: Answer) -> list[str]:
    """Lines printed after the answer: sources, or a warning when unsupported."""
    if answer.not_found:
        return []
    lines = [""]
    if answer.citations:
        lines.append("Sources:")
        lines += [f"- [{c.n}] {c.label}" for c in answer.citations]
    if answer.invalid_citations:
        numbers = ", ".join(f"[{n}]" for n in answer.invalid_citations)
        lines.append(f"(warning: ignored citations that match no source: {numbers})")
    if not answer.supported:
        lines.append("(warning: answer has no valid citations)")
    return lines


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    if not args.questions.is_file():
        raise CliError(f"No such question file: {args.questions}")
    if not args.samples.is_dir():
        raise CliError(f"No such samples folder: {args.samples}")

    print(
        f"model={settings.llm_model} chunk_size={settings.chunk_size}"
        f" chunk_overlap={settings.chunk_overlap} top_k={settings.top_k}"
        f" min_similarity={settings.min_similarity}"
        f" injection_threshold={settings.injection_threshold}"
    )
    embedder = factory.make_embedder(settings)
    generator = factory.make_generator(settings)
    scanner = factory.make_scanner(settings)
    try:
        result = evaluate.run_eval(
            settings,
            args.questions,
            args.samples,
            embedder,
            generator,
            scanner,
            on_result=lambda row: print(evaluate.format_row(row), flush=True),
        )
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    print()
    print(evaluate.format_table(result))
    return 0


def _fail(message: str, code: int = 1) -> int:
    print(safe_for_terminal(message), file=sys.stderr)
    return code


def _tolerate_unencodable_output() -> None:
    """Replace characters the console cannot encode instead of crashing mid-answer."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


if __name__ == "__main__":
    sys.exit(main())
