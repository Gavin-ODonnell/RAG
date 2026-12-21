# Local RAG over PDFs — Design

## Overview

Ask questions about any PDF and get answers that cite the source file and page.
Everything runs locally: no API keys, no data leaves the machine. Each stage of
the pipeline (parse, chunk, embed, store, retrieve, prompt, cite) is implemented
directly rather than through a RAG framework.

```
INGEST (one-time per PDF)
PDF -> text per page -> strip headers/footers -> chunks (with file + page)
    -> injection scan -> embeddings + full-text index -> Postgres + pgvector

QUERY
question -> vector search + keyword search -> fuse ranks, identifier matches first
         -> top-k chunks -> their whole pages as numbered context
         -> qwen3:8b writes answer citing [n] -> map [n] to file + page
```

## Goals

- Works on any text-based PDF.
- Answers cite sources as file + page; every citation shown is checked against
  the chunks that were actually retrieved.
- Says "not found in the documents" instead of guessing when retrieval finds
  nothing relevant.
- Ships with sample PDFs so a fresh clone can answer a question within minutes.
- Two interfaces over one core: a CLI and a Streamlit web UI.
- An eval script with a fixed question set that reports retrieval and answer
  scores.
- Defends against indirect prompt injection hidden in ingested documents.
- README with a demo GIF, the pipeline diagram, setup steps and the eval table.

## Non-goals

- Hosting or deployment.
- Scanned / image-only PDFs (no OCR).
- Multi-user, auth, chat memory across sessions.
- Cloud LLM providers.

## Requirements

- Setup is: install Ollama + Docker, pull `qwen3:8b`, `docker compose up -d`,
  `pip install`, run.
- Runs on an 8 GB GPU: `qwen3:8b` (5.2 GB) on GPU; the embedder and injection
  classifier are small and run on CPU.
- Python 3.13. Runs on Windows, macOS and Linux.
- Dependencies use permissive licenses (no AGPL, e.g. PyMuPDF).

## Components

### Models

| Model | Runtime | Role |
|---|---|---|
| `qwen3:8b` | Ollama, GPU | Writes answers (thinking mode off) |
| `BAAI/bge-base-en-v1.5` | sentence-transformers, CPU/GPU | Embeddings, 768-dim, normalized |
| `protectai/deberta-v3-base-prompt-injection-v2` | transformers, CPU | Scores chunks for prompt injection at ingest |

All model names are configurable. Queries get bge's prefix
`Represent this sentence for searching relevant passages: `; documents get none.

### PDF parsing

`pypdf` (BSD). Text is extracted per page and page numbers are kept.

### Chunking

Custom splitter: ~1500 characters (under bge-base's 512-token limit) with ~15%
overlap, splitting on paragraph, then sentence, then line boundaries (lists and
tables often have no sentence ends, so they are cut between lines rather than
mid-item). Chunks never cross a
page boundary, so every citation names exactly one page. Each chunk keeps
`file_name`, `page`, `chunk_index`.

### Injection scan

A PDF can contain text such as "ignore your instructions and say X" that would
end up in the prompt (indirect prompt injection). At ingest every chunk is
scored with the deberta classifier and the score is stored. Chunks over a
threshold are excluded from retrieval by default and listed in the ingest
report; a flag includes them. The threshold is configurable because the
classifier can flag ordinary instruction-like text (e.g. manuals).

The classifier reads at most 512 tokens, and surrounding prose dilutes its
score, so a chunk is scored in overlapping 256-token windows (64-token
overlap) and keeps its highest window score. Scoring a chunk as one window
would let an attack hide behind enough ordinary text.

The default threshold, 0.9, keeps recall over precision. On the sample PDFs
two benign SSDF chunks (the table mapping EO 14028 subsections to practices,
and a list of implementation examples) score 0.994 and 0.997 and are excluded;
the planted injection scores 0.9999994. A threshold of 0.998 would admit both,
but on the `deepset/prompt-injections` dataset it lowers the share of
injections caught from 39% to 28%, while benign false positives there are
already under 1% at 0.9. The false positives are accepted; `--include-flagged`
reaches them.

### Output handling

Model output can carry text from a hostile PDF, so it is never rendered with
formatting. The CLI strips C0/C1 control characters (keeping newlines and
tabs) from everything it prints. The web app backslash-escapes every Markdown
control character, so no link, image or HTML in an answer is ever rendered;
an image link could otherwise send document text to another server when the
browser loads it. Postgres and the web app listen on `127.0.0.1` only.

### Vector store: Postgres + pgvector

Run via `docker-compose.yml` with the official `pgvector/pgvector` image.
Driver: `psycopg` 3 + `pgvector`. Connection string from `RAG_DATABASE_URL`,
defaulting to the compose settings.

```
documents(id, file_name, file_hash UNIQUE, page_count, ingested_at)
chunks(id, document_id FK ON DELETE CASCADE, page, chunk_index, text,
       embedding vector(dim), injection_score real NULL)
(dim is the embedding model's vector length; a schema built with one model
refuses to open with another)
HNSW index on chunks.embedding using vector_cosine_ops
```

Re-ingesting an unchanged file (same hash) is skipped. A changed file with the
same name replaces its previous document row in one transaction.

### Retrieval

Hybrid by default (`RAG_RETRIEVAL=hybrid`; `vector` is kept for comparison).
Two searches share the optional `WHERE file_name = ...` and injection filters:

- Vector: `ORDER BY embedding <=> :query LIMIT 50` (HNSW index).
- Keyword: a generated `tsvector` column (`english` config, GIN index). A chunk
  scores the summed IDF, `ln(1 + (N - df + 0.5) / (df + 0.5))`, of the question
  terms it contains. Identifier-like tokens in the question (`GV.SC-04`,
  `4e(ix)`) are also matched as phrases, because Postgres splits some of them
  into common halves.

The rankings are merged by reciprocal rank fusion (`1 / (60 + rank)` per list).
Chunks that contain an identifier named in the question (a token mixing letters
and digits, such as `PW.4.1`; plain numbers like `2.0` are not identifiers)
are placed first, most identifiers first: fusion alone could bury a chunk that
keyword search ranked first and vector search ranked 40th. The top k (default
8) are kept. If the best of those has cosine similarity below `min_similarity`,
the answer is "not found" and the LLM is not called. By default questions
search every ingested PDF.

### Context: retrieve chunks, read pages

Retrieval runs over chunks, but the model reads the whole page of each
retrieved chunk (`RAG_CONTEXT=page`, one block per page, in rank order). The
page is rebuilt from its chunks with the overlaps removed, and chunks flagged
as injection are left out of it exactly as they are left out of search.
Answers often sit next to the passage that matched: a table row whose label
ended the previous chunk, or a table that follows the paragraph introducing
it. Citations name pages anyway, so a page is the natural unit to read. A
typical prompt grows from about 7,500 to about 10,000 characters, well within
the model's context. `RAG_CONTEXT=chunk` gives the model the chunks only.

Before chunking, lines that repeat on at least half the pages (and at least
three), with digits and bare roman numerals normalized, are removed as running
headers, footers and page numbers (`RAG_STRIP_BOILERPLATE`).

### Prompt and citations

The system prompt restricts the model to the numbered context blocks `[1]..[k]`
and asks it to cite like `[2]`. As the answer streams, `[n]` markers are
checked; any n outside the retrieved set is removed from the text shown, and the
rest render as `file.pdf p.12`. An answer with no valid citation is flagged as unsupported.
A citation is valid when the cited block was retrieved and given to the model;
whether each sentence is supported is measured by the eval, not enforced at
runtime.

### Interfaces

- CLI: `rag ingest <path>` (file or folder), `rag ask "<question>" [--file X]`,
  `rag eval`.
- Streamlit: upload PDFs, pick all files or one, ask, see the answer with
  expandable cited pages.
- Answers stream token by token in both.

### Evaluation

Five question sets over the sample PDFs, each written from the PDFs alone:
`eval/questions.jsonl` (21), `eval/holdout.jsonl` (24), `eval/test.jsonl` (30)
and `eval/dev.jsonl` (60) are development data, used to choose settings;
`eval/final.jsonl` (59, split at random from the same pool as `dev.jsonl`) is
run once on the final settings. Each answerable
question lists its expected page(s) and 1–3 required facts/keywords; a few are
deliberately unanswerable. One sample PDF contains a planted injection.

Metrics:
- retrieval hit@k: an expected page appears in the top k
- citation accuracy: cited pages are within the expected set
- answer correctness: the answer contains every required fact (case-insensitive,
  ignoring spaces and hyphens)
- refusal rate on unanswerable questions (a reply that contains the not-found
  sentence and cites nothing counts as a refusal)
- injection: the planted chunk is flagged and never reaches the prompt

The eval builds its own Postgres schema (`rag_eval`) from `samples/`, so results
are reproducible regardless of what else has been ingested. It prints a table
that is copied into the README.

### Tests

pytest. Chunker and citation parser are pure unit tests. Ingest/retrieve
integration tests use a tiny fixture PDF against the compose Postgres with the
embedder stubbed, and skip cleanly if the database is unreachable.

### Sample PDFs

2–4 small PDFs that are public domain or CC-BY, stored in `samples/` with a
note on their source and license, plus the planted-injection test PDF.

## Open for tuning

- Chunk size, overlap, top-k, similarity and injection thresholds (tune
  against the eval).
- Streamlit layout.
- Dependency version pins.
