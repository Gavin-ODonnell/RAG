"""Text embeddings.

``Embedder`` is the interface the pipeline depends on; ``BgeEmbedder`` implements
it with a sentence-transformers model. The model library is imported lazily so
that importing this module stays cheap.
"""

from typing import Protocol

import numpy as np

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Maps text to L2-normalized float32 vectors of length ``dim``."""

    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages; returns shape ``(len(texts), dim)``."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query; returns shape ``(dim,)``."""
        ...


def _load_model(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


class BgeEmbedder:
    """BGE embedding model via sentence-transformers.

    Queries get the BGE retrieval instruction prefix; documents are embedded as is.
    """

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = _load_model(model_name, device)
        # Newer sentence-transformers renamed the dimension accessor.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or getattr(
            self._model, "get_sentence_embedding_dimension"
        )
        self.dim = int(get_dim())

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([QUERY_PREFIX + text])[0]
