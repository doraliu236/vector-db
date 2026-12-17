"""Quick check: how does brute-force search time grow with N?

Run: .venv/bin/python -m benchmarks.time_search
"""

import time

import numpy as np

from engine.store import VectorStore

DIM = 384
QUERIES = 50


def median_search_ms(store: VectorStore, queries: np.ndarray, k: int = 10) -> float:
    """Time each query separately and return the median in milliseconds."""
    times = []
    for q in queries:
        start = time.perf_counter()
        store.search(q, k=k)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def main() -> None:
    rng = np.random.default_rng(0)
    queries = rng.standard_normal((QUERIES, DIM)).astype(np.float32)

    print(f"dim={DIM}, k=10, median of {QUERIES} queries")
    print(f"{'N':>9}  {'ms/query':>9}")
    for n in [1_000, 10_000, 50_000, 100_000]:
        store = VectorStore(dim=DIM)
        vectors = rng.standard_normal((n, DIM)).astype(np.float32)
        store.add_many([str(i) for i in range(n)], list(vectors))
        print(f"{n:>9,}  {median_search_ms(store, queries):>9.2f}")


if __name__ == "__main__":
    main()
