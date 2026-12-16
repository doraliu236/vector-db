"""Tests for the brute-force VectorStore."""

import numpy as np
import pytest

from engine.store import VectorStore, cosine_similarity


def test_cosine_similarity_known_angles():
    """Same direction is 1, perpendicular is 0, opposite is -1."""
    assert cosine_similarity(np.array([1, 1]), np.array([2, 2])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1, 0]), np.array([0, 1])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1, 0]), np.array([-1, 0])) == pytest.approx(-1.0)


def test_vector_is_its_own_nearest_neighbor():
    """Searching with a stored vector returns that vector first, with score 1."""
    s = VectorStore(dim=3)
    s.add("a", [1, 2, 3])
    s.add("b", [-3, 0, 1])
    s.add("c", [0, 5, -1])

    results = s.search([0, 5, -1], k=1)

    assert results[0][0] == "c"
    assert results[0][1] == pytest.approx(1.0)

def test_search_returns_best_first():
    """Results come back sorted from most to least similar."""
    s = VectorStore(dim=2)
    s.add("north", [0,1])
    s.add("east", [1,0])
    s.add("ne", [1,1])
    s.add("west", [-1,0])

    results = s.search([1, 0.2], k=4)
    # Each result is (id, score, metadata); keep only the IDs to check the order
    ids = [r[0] for r in results]
    scores = [r[1] for r in results]

    assert ids == ["east", "ne", "north", "west"]
    assert scores == sorted(scores, reverse=True)
    