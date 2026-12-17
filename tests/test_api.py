"""Tests for the FastAPI server, using a tiny fake model and store (no downloads)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main
from engine.store import VectorStore


class FakeModel:
    """Stands in for the sentence-transformers model: 'sea' points one way, anything else another."""

    def encode(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0]) if "sea" in text else np.array([0.0, 1.0])


def make_client() -> TestClient:
    store = VectorStore(dim=2)
    store.add("ship", [1, 0.1], {"id": "ship", "title": "Ship at Sea"})
    store.add("cat", [0, 1], {"id": "cat", "title": "Cat"})
    main.state.update(model=FakeModel(), store=store)
    return TestClient(main.app)  # not used as a context manager, so startup loading is skipped


def test_search_returns_ranked_results():
    res = make_client().get("/search", params={"q": "stormy sea", "k": 2})
    assert res.status_code == 200
    titles = [r["title"] for r in res.json()["results"]]
    assert titles == ["Ship at Sea", "Cat"]


def test_search_rejects_blank_and_bad_k():
    client = make_client()
    assert client.get("/search", params={"q": "   "}).status_code == 422
    assert client.get("/search", params={"q": "sea", "k": 0}).status_code == 422


def test_load_store_checks_lengths(tmp_path):
    records = tmp_path / "r.jsonl"
    records.write_text(json.dumps({"id": "a", "text": "x"}) + "\n")
    vectors = tmp_path / "v.npy"
    np.save(vectors, np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        main.load_store(records, vectors)
