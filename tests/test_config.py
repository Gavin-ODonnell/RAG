import pytest

from pdfrag.config import Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.database_url == "postgresql://rag:rag@localhost:5433/rag"
    assert s.llm_model == "qwen3:8b"
    assert s.top_k == 8 and s.chunk_size == 1500 and s.chunk_overlap == 100
    assert s.min_similarity == 0.5 and s.injection_threshold == 0.9
    assert s.embed_model == "BAAI/bge-base-en-v1.5"
    assert s.upload_dir == "data/uploads"


def test_env_override_casts_types():
    s = Settings.from_env({"RAG_TOP_K": "8", "RAG_MIN_SIMILARITY": "0.4", "RAG_LLM_MODEL": "x"})
    assert s.top_k == 8 and s.min_similarity == 0.4 and s.llm_model == "x"


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="RAG_CHUNK_OVERLAP"):
        Settings.from_env({"RAG_CHUNK_SIZE": "500", "RAG_CHUNK_OVERLAP": "500"})


def test_dotenv_file_is_read_and_real_env_wins(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\nRAG_TOP_K=9\nRAG_LLM_MODEL = \"from-file\"\nexport RAG_CHUNK_OVERLAP=50\n\nNOT_RAG=1\n",
        encoding="utf-8",
    )
    s = Settings.from_env({"RAG_LLM_MODEL": "from-env"}, dotenv=dotenv)
    assert s.top_k == 9 and s.chunk_overlap == 50 and s.llm_model == "from-env"


def test_missing_dotenv_is_fine(tmp_path):
    assert Settings.from_env({}, dotenv=tmp_path / "nope.env").top_k == Settings().top_k


def test_bool_and_retrieval_settings():
    s = Settings.from_env({"RAG_STRIP_BOILERPLATE": "false", "RAG_RETRIEVAL": "vector"})
    assert s.strip_boilerplate is False and s.retrieval == "vector"
    assert Settings.from_env({}).retrieval == "hybrid" and Settings.from_env({}).strip_boilerplate is True
    with pytest.raises(ValueError, match="RAG_STRIP_BOILERPLATE"):
        Settings.from_env({"RAG_STRIP_BOILERPLATE": "maybe"})
    with pytest.raises(ValueError, match="RAG_RETRIEVAL"):
        Settings.from_env({"RAG_RETRIEVAL": "magic"})
