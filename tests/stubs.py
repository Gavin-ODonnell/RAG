"""Deterministic stand-ins for the model-backed components, for tests."""

import hashlib
import re

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


class StubEmbedder:
    """Bag-of-words hashing embedder: texts that share words get similar vectors.

    Each lowercase word is hashed to one dimension and counted; the count vector
    is L2-normalized. Text without words maps to the zero vector.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest, "little") % self.dim] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)
