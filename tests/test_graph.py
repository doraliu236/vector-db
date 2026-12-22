"""Tests for the single-layer neighbor graph and graph search."""

import numpy as np
import pytest

from engine.graph import beam_search, build_knn_graph, greedy_search, make_undirected
from engine.store import VectorStore

EAST, NORTH, NE, WEST = 0, 1, 2, 3


def compass_vectors() -> np.ndarray:
    s = VectorStore(dim=2)
    s.add_many(["east", "north", "ne", "west"], [[1, 0], [0, 1], [1, 1], [-1, 0]])
    return s.vectors


def random_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    vecs = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def brute_force_top_k(vectors: np.ndarray, query: np.ndarray, k: int) -> list[int]:
    return np.argsort(-(vectors @ query))[:k].tolist()


def test_knn_graph_has_m_neighbors_and_no_self_links():
    vecs = random_vectors(200, 8)
    graph = build_knn_graph(vecs, M=5, batch_size=64)  # small batches to exercise the batching
    assert all(len(nbrs) == 5 for nbrs in graph)
    assert all(i not in nbrs for i, nbrs in enumerate(graph))


def test_knn_graph_neighbors_match_brute_force():
    vecs = random_vectors(100, 8)
    graph = build_knn_graph(vecs, M=4, batch_size=32)
    for i in range(len(vecs)):
        expected = brute_force_top_k(vecs, vecs[i], 5)[1:]  # first is the node itself
        assert set(graph[i]) == set(expected)


def test_make_undirected_is_symmetric_and_keeps_input():
    one_way = [[NE], [NE], [EAST], [NORTH]]
    two_way = make_undirected(one_way)
    assert two_way == [[NE], [NE, WEST], [EAST, NORTH], [NORTH]]
    assert one_way == [[NE], [NE], [EAST], [NORTH]]  # input not modified
    for i, nbrs in enumerate(two_way):
        for j in nbrs:
            assert i in two_way[j]


def test_greedy_gets_stuck_on_one_way_graph_but_not_two_way():
    vecs = compass_vectors()
    query = np.array([-1, 0.1])
    one_way = build_knn_graph(vecs, M=1)
    assert greedy_search(vecs, one_way, query, entry=EAST) == [EAST, NE]  # local minimum
    assert greedy_search(vecs, make_undirected(one_way), query, entry=EAST) == [EAST, NE, NORTH, WEST]


def test_beam_search_matches_brute_force_at_high_ef():
    """Key test: with ef as large as the dataset, graph search must equal exact search."""
    vecs = random_vectors(300, 16)
    graph = make_undirected(build_knn_graph(vecs, M=8))
    for query in random_vectors(20, 16, seed=1):
        found = [node for node, _ in beam_search(vecs, graph, query, k=10, ef=len(vecs))]
        assert found == brute_force_top_k(vecs, query, 10)


def test_beam_search_returns_k_results_sorted_best_first():
    vecs = random_vectors(300, 16)
    graph = make_undirected(build_knn_graph(vecs, M=8))
    results = beam_search(vecs, graph, random_vectors(1, 16, seed=2)[0], k=7, ef=3)  # ef < k is raised to k
    sims = [sim for _, sim in results]
    assert len(results) == 7
    assert sims == sorted(sims, reverse=True)


def test_build_rejects_bad_m():
    with pytest.raises(ValueError):
        build_knn_graph(random_vectors(10, 4), M=10)
