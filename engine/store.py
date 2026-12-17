"""Brute-force vector storage and search (Stage 1)."""

from typing import Any

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine of the angle between a and b (from -1 to 1)."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cosine similarity is undefined for zero vectors")
    return float(np.dot(a, b) / (norm_a * norm_b))


class VectorStore:
    """Holds vectors with IDs and metadata, and finds the most similar ones."""

    def __init__(self, dim: int) -> None:
        """Create an empty store for vectors with `dim` numbers each."""
        self.dim = dim
        self.ids: list[str] = []
        self.metadata: list[dict[str, Any]] = []
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self._id_to_index: dict[str, int] = {}

    def _normalize(self, vector:list[float]) -> np.ndarray:
        """Convert to a float32 array, check its shape, and scale it to length 1."""
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(f"Expected shape ({self.dim},), got {vec.shape}")

        norm = np.linalg.norm(vec)
        if norm == 0:
            raise ValueError("Cannot normalize a zero vector")
        vec = vec / norm
        return vec

    def add(self, id: str, vector: list[float], metadata: dict[str, Any] | None = None) -> None:
        """Store one vector (normalized to length 1) under a unique ID."""
        self.add_many([id], [vector], [metadata])

    def add_many(
        self,
        ids: list[str],
        vectors: list[list[float]],
        metadatas: list[dict[str, Any] | None] | None = None,
    ) -> None:
        """Store a batch of vectors at once, growing the matrix only one time."""
        if metadatas is None:
            metadatas = [None] * len(ids)
        if not (len(ids) == len(vectors) == len(metadatas)):
            raise ValueError("ids, vectors and metadatas must have the same length")
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate IDs within the batch")
        for id in ids:
            if id in self._id_to_index:
                raise ValueError(f"ID already exists: {id}")

        if not ids:
            return
        new_rows = np.stack([self._normalize(v) for v in vectors])

        for id, meta in zip(ids, metadatas):
            self._id_to_index[id] = len(self.ids)
            self.ids.append(id)
            self.metadata.append(meta or {})
        self.vectors = np.vstack([self.vectors, new_rows])

    def search(self, query: list[float], k: int = 5) -> list[tuple[str, float, dict[str, Any]]]:
        """Return the k most similar items as (id, score, metadata), best first."""
        if len(self.ids) == 0:
            return []

        q = self._normalize(query)
    
        scores = self.vectors @ q
        k = min(k, len(self.ids))
        top = np.argsort(-scores)[:k]

        return [(self.ids[i], float(scores[i]), self.metadata[i]) for i in top]
