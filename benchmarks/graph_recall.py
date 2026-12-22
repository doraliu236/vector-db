"""Recall and speed of single-layer graph search vs brute force, on the Met embeddings.

Run: .venv/bin/python -m benchmarks.graph_recall
Needs data/met_embeddings.npy (from scripts/embed.py).
"""

import time

import numpy as np

from engine.graph import beam_search, build_knn_graph, make_undirected

K = 10
M = 16
NUM_QUERIES = 500
EF_VALUES = [10, 20, 50, 100, 200]


def recall_at_k(found: list[int], truth: list[int]) -> float:
    """Fraction of the true top-k that the approximate search also returned."""
    return len(set(found) & set(truth)) / len(truth)


def main() -> None:
    vecs = np.load("data/met_embeddings.npy")
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    # Hold out some records as queries so a query is never in the index itself.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(vecs))
    queries, base = vecs[order[:NUM_QUERIES]], vecs[order[NUM_QUERIES:]]
    print(f"index: {len(base):,} vectors, dim {base.shape[1]}; {NUM_QUERIES} held-out queries; k={K}, M={M}")

    start = time.perf_counter()
    graph = make_undirected(build_knn_graph(base, M=M))
    degrees = [len(n) for n in graph]
    print(f"graph built in {time.perf_counter() - start:.1f}s; neighbors per node: "
          f"mean {np.mean(degrees):.1f}, max {max(degrees)}")

    start = time.perf_counter()
    truth = [np.argsort(-(base @ q))[:K].tolist() for q in queries]
    brute_ms = (time.perf_counter() - start) * 1000 / NUM_QUERIES
    print(f"\nbrute force: recall 1.000, {brute_ms:.2f} ms/query, scores {len(base):,} vectors/query")

    print(f"\n{'ef':>5}  {'recall@10':>9}  {'ms/query':>8}  {'vectors scored':>14}")
    for ef in EF_VALUES:
        recalls, scored = [], []
        start = time.perf_counter()
        for q, t in zip(queries, truth):
            found = [node for node, _ in beam_search(base, graph, q, k=K, ef=ef)]
            recalls.append(recall_at_k(found, t))
        ms = (time.perf_counter() - start) * 1000 / NUM_QUERIES
        # Count distance computations separately (an implementation-independent cost measure).
        for q in queries[:100]:
            scored.append(count_scored(base, graph, q, ef))
        print(f"{ef:>5}  {np.mean(recalls):>9.3f}  {ms:>8.2f}  {np.mean(scored):>14,.0f}")


class RowCounter:
    """Wraps the vector matrix and counts row lookups, i.e. how many similarities get computed."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.count = 0

    def __getitem__(self, i: int) -> np.ndarray:
        self.count += 1
        return self.data[i]


def count_scored(vectors: np.ndarray, graph: list[list[int]], query: np.ndarray, ef: int) -> int:
    """How many vectors beam search computes a similarity for."""
    counter = RowCounter(vectors)
    beam_search(counter, graph, query, k=K, ef=ef)  # type: ignore[arg-type]
    return counter.count


if __name__ == "__main__":
    main()
