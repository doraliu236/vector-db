"""Single-layer neighbor graph for approximate nearest-neighbor search (Stage 3)."""

import numpy as np


def build_knn_graph(vectors: np.ndarray, M: int, batch_size: int = 1024) -> list[list[int]]:
    """Link each vector to its M most similar other vectors.

    `vectors` must already be normalized (like VectorStore.vectors), so a dot product is cosine similarity.
    Returns an adjacency list: neighbors[i] is a list of M row numbers.
    """
    n = len(vectors)
    if not 0 < M < n:
        raise ValueError(f"M must be between 1 and {n - 1}, got {M}")

    neighbors: list[list[int]] = []
    for start in range(0, n, batch_size):
        block = vectors[start : start + batch_size]      # up to batch_size rows, shape (b, d)
        sims = block @ vectors.T                         # similarity of each row to every vector, (b, n)
        for row in range(len(block)):
            sims[row, start + row] = -np.inf             # a node is not its own neighbor
        top = np.argsort(-sims, axis=1)[:, :M]           # best M per row, shape (b, M)
        neighbors.extend(top.tolist())
    return neighbors


def make_undirected(neighbors: list[list[int]]) -> list[list[int]]:
    """Add the reverse of every edge, so if i links to j, then j also links to i."""
    result = [list(nbrs) for nbrs in neighbors]      # copy, so the input isn't changed
    linked = [set(nbrs) for nbrs in neighbors]       # fast "is j already linked?" checks
    for i, nbrs in enumerate(neighbors):
        for j in nbrs:
            if i not in linked[j]:
                result[j].append(i)
                linked[j].add(i)
    return result
