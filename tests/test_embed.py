import numpy as np
import pytest

from tests.stubs import StubEmbedder

BGE = "BAAI/bge-base-en-v1.5"
DIM = 768


def model_cached(repo_id: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo_id, "config.json"), str)


requires_bge = pytest.mark.skipif(not model_cached(BGE), reason=f"{BGE} not in the local HF cache")


@pytest.fixture(scope="module")
def bge():
    from pdfrag.embed import BgeEmbedder

    return BgeEmbedder(BGE, device="cpu")


@pytest.mark.models
@requires_bge
def test_bge_shapes_and_norm(bge):
    vectors = bge.embed_documents(["The cat sat on the mat.", "Rivers flow to the sea."])
    assert bge.dim == DIM
    assert vectors.shape == (2, DIM)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    query = bge.embed_query("Where do rivers go?")
    assert query.shape == (DIM,)
    assert query.dtype == np.float32
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-4)


@pytest.mark.models
@requires_bge
def test_bge_query_closer_to_relevant_doc(bge):
    docs = bge.embed_documents(
        [
            "Photosynthesis lets green plants turn sunlight, water and carbon dioxide into glucose.",
            "Capital gains tax applies when an asset is sold for more than its purchase price.",
        ]
    )
    query = bge.embed_query("How do plants make food?")
    plants, tax = docs @ query
    assert plants > tax


@pytest.mark.models
@requires_bge
def test_bge_empty_input(bge):
    assert bge.embed_documents([]).shape == (0, DIM)


def test_bge_applies_query_prefix_only_to_queries(monkeypatch):
    from pdfrag import embed

    seen: list[list[str]] = []

    class FakeModel:
        def get_embedding_dimension(self):
            return 4

        def encode(self, texts, **kwargs):
            seen.append(list(texts))
            assert kwargs.get("normalize_embeddings") is True
            return np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(embed, "_load_model", lambda name, device: FakeModel())
    embedder = embed.BgeEmbedder("fake")
    embedder.embed_documents(["doc text"])
    embedder.embed_query("question")
    assert seen == [["doc text"], [embed.QUERY_PREFIX + "question"]]
    assert embed.QUERY_PREFIX == "Represent this sentence for searching relevant passages: "


def test_stub_embedder_similarity():
    stub = StubEmbedder()
    docs = stub.embed_documents(
        ["green plants use sunlight to make food", "tax law covers capital gains on assets"]
    )
    assert docs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(docs, axis=1), 1.0)
    query = stub.embed_query("how do plants make food")
    assert query.shape == (384,)
    shared, disjoint = docs @ query
    assert shared > disjoint
    again = stub.embed_query("how do plants make food")
    assert np.array_equal(query, again)
