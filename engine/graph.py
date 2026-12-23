"""Single-layer neighbor graph for approximate nearest-neighbor search (Stage 3)."""

import heapq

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


def greedy_search(vectors: np.ndarray, neighbors: list[list[int]], query: np.ndarray, entry: int = 0) -> list[int]:
    """Walk from `entry` to whichever neighbor is more similar to the query, until none is.

    Returns the path of visited nodes; the last one is the answer.
    """
    current = entry
    current_sim = float(vectors[current] @ query)
    path = [current]
    while True:
        best, best_sim = current, current_sim
        for j in neighbors[current]:
            sim = float(vectors[j] @ query)
            if sim > best_sim:
                best, best_sim = j, sim
        if best == current:
            return path              # no neighbor is closer: stop here
        current, current_sim = best, best_sim
        path.append(current)


def beam_search(
    vectors: np.ndarray,
    neighbors: list[list[int]],
    query: np.ndarray,
    k: int = 10,
    ef: int = 50,
    entry: int = 0,
) -> list[tuple[int, float]]:
    """Explore the graph keeping the `ef` best nodes found so far; return the top k as (node, similarity)."""
    ef = max(ef, k)                                   # can't return k results while keeping fewer than k
    entry_sim = float(vectors[entry] @ query)
    candidates = [(-entry_sim, entry)]                # min-heap on -sim: most similar candidate on top
    results = [(entry_sim, entry)]                    # min-heap on sim: least similar result on top
    visited = {entry}

    while candidates:
        neg_sim, node = heapq.heappop(candidates)
        if -neg_sim < results[0][0] and len(results) >= ef:
            break                                     # best remaining candidate can't beat our worst result
        for nbr in neighbors[node]:
            if nbr in visited:
                continue
            visited.add(nbr)
            sim = float(vectors[nbr] @ query)
            if len(results) < ef or sim > results[0][0]:
                heapq.heappush(candidates, (-sim, nbr))
                heapq.heappush(results, (sim, nbr))
                if len(results) > ef:
                    heapq.heappop(results)            # drop the least similar result

    best = sorted(results, reverse=True)[:k]          # most similar first
    return [(node, sim) for sim, node in best]
