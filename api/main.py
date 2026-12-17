"""FastAPI server: semantic search over museum records using our VectorStore.

Run: .venv/bin/uvicorn api.main:app --reload
Then open http://127.0.0.1:8000
"""

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from engine.store import VectorStore

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
MODEL_NAME = "all-MiniLM-L6-v2"  # must match scripts/embed.py
STATIC_DIR = Path(__file__).parent / "static"

state: dict[str, Any] = {}


def load_store(records_path: Path, vectors_path: Path) -> VectorStore:
    """Build a VectorStore from a JSONL file and its matching embeddings matrix."""
    with records_path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    vectors = np.load(vectors_path)
    if len(records) != len(vectors):
        raise ValueError(f"{len(records)} records but {len(vectors)} vectors")
    store = VectorStore(dim=vectors.shape[1])
    store.add_many([r["id"] for r in records], list(vectors), records)
    return store


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model and data once at startup, not on every request."""
    from sentence_transformers import SentenceTransformer

    state["model"] = SentenceTransformer(MODEL_NAME)
    state["store"] = load_store(DATA_DIR / "met.jsonl", DATA_DIR / "met_embeddings.npy")
    yield
    state.clear()


app = FastAPI(title="vector-db", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, Any]:
    store: VectorStore | None = state.get("store")
    return {"ok": store is not None, "count": len(store.ids) if store else 0}


@app.get("/search")
def search(q: str = Query(..., min_length=1, max_length=500), k: int = Query(10, ge=1, le=100)) -> dict[str, Any]:
    """Embed the query text and return the k most similar records."""
    q = q.strip()
    if not q:
        raise HTTPException(status_code=422, detail="Query must not be blank")
    query_vector = state["model"].encode(q)
    results = state["store"].search(query_vector, k=k)
    return {
        "query": q,
        "results": [{**meta, "score": round(score, 4)} for _, score, meta in results],
    }
