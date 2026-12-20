from pdfrag.config import Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.database_url == "postgresql://rag:rag@localhost:5433/rag"
    assert s.llm_model == "qwen3:8b"
    assert s.top_k == 5 and s.chunk_size == 1500 and s.chunk_overlap == 100
    assert s.min_similarity == 0.5 and s.injection_threshold == 0.9
    assert s.upload_dir == "data/uploads"


def test_env_override_casts_types():
    s = Settings.from_env({"RAG_TOP_K": "8", "RAG_MIN_SIMILARITY": "0.4", "RAG_LLM_MODEL": "x"})
    assert s.top_k == 8 and s.min_similarity == 0.4 and s.llm_model == "x"
