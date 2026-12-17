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


def test_search_empty_store_returns_nothing():
    assert VectorStore(dim=3).search([1, 0, 0]) == []


def test_k_larger_than_store_returns_everything():
    s = VectorStore(dim=2)
    s.add("a", [1, 0])
    s.add("b", [0, 1])
    assert len(s.search([1, 0], k=10)) == 2


@pytest.mark.parametrize("bad", [[1, 0], [1, 0, 0, 0]])
def test_wrong_dimension_raises(bad):
    s = VectorStore(dim=3)
    with pytest.raises(ValueError):
        s.add("x", bad)
    s.add("ok", [1, 0, 0])
    with pytest.raises(ValueError):
        s.search(bad)


def test_zero_vector_raises():
    s = VectorStore(dim=2)
    with pytest.raises(ValueError):
        s.add("zero", [0, 0])
    s.add("a", [1, 0])
    with pytest.raises(ValueError):
        s.search([0, 0])


def test_duplicate_id_raises_and_store_is_unchanged():
    s = VectorStore(dim=2)
    s.add("a", [1, 0])
    with pytest.raises(ValueError):
        s.add_many(["b", "a"], [[0, 1], [1, 1]])
    assert s.ids == ["a"]
    assert s.vectors.shape == (1, 2)


def test_add_many_matches_add():
    ids = ["a", "b", "c"]
    vecs = [[1, 2], [-3, 1], [0, 5]]
    one_by_one, batch = VectorStore(dim=2), VectorStore(dim=2)
    for i, v in zip(ids, vecs):
        one_by_one.add(i, v, {"name": i})
    batch.add_many(ids, vecs, [{"name": i} for i in ids])

    assert batch.ids == one_by_one.ids
    assert batch.metadata == one_by_one.metadata
    assert np.allclose(batch.vectors, one_by_one.vectors)
    assert batch.search([1, 1]) == one_by_one.search([1, 1])
