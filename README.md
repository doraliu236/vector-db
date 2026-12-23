# vector-db

**A vector database built from scratch in Python, with a hand-written HNSW index, powering semantic search over museum artworks.**

No vector-database libraries (no FAISS, hnswlib or Annoy in the engine) and no external database: storage, search and the index are all implemented here, with NumPy for the vector math. FAISS will be used only as a benchmark baseline.

> 🚧 **Status:** in active development. Stages 1–3 are done (exact search, end-to-end demo, graph-based approximate search reaching **95% recall@10 while scoring 4% of the vectors**); full HNSW is next. See the [roadmap](#roadmap).

---

## What it does

Type a description like *"stormy sea with ships"* and get back artworks that **match the meaning**, not just the words:

```
> stormy sea with ships
  0.69  A Ship in a Stormy Sea      | Ivan Aivazovsky
  0.66  Ships in a Stormy Sea       | Ludolf Backhuysen
  0.53  Perils of the Sea           | Winslow Homer
  0.53  A Ship at Sea               | Ludolf Backhuysen
```

*"Perils of the Sea"* shares no keyword with "stormy" or "ships", yet ranks third. That's semantic search: text is turned into **embeddings** (vectors where similar meanings sit close together) and the database finds the nearest vectors to the query.

## How it works

```
  Met Open Access CSV
          │  scripts/load_met.py     normalize records → shared format
          ▼
   20,000 artworks (JSONL)
          │  scripts/embed.py        all-MiniLM-L6-v2 → 384-dim vectors
          ▼
   engine/store.py  VectorStore      normalized float32 matrix + IDs + metadata
          │
          ▼
   api/main.py  FastAPI  GET /search?q=...&k=10   →  JSON results  →  search page
```

**Search today (exact / brute force):** vectors are normalized to length 1 when stored, so cosine similarity becomes a plain dot product. A query is scored against every stored vector with one matrix–vector product, then the top-k are selected.

- Cost: **O(N·d)** per query (N vectors × d dimensions)
- Batch inserts are **atomic**: every input is validated before anything is stored

**Measured scaling** (`benchmarks/time_search.py`, d = 384, median of 50 queries):

| Vectors (N) | ms / query |
|---:|---:|
| 1,000 | 0.08 |
| 10,000 | 0.53 |
| 50,000 | 2.96 |
| 100,000 | 6.39 |

Latency grows linearly with N, so exact search would take seconds per query at 100M vectors. That's the problem the graph index solves.

### Approximate search: neighbor graph (`engine/graph.py`)

Instead of scoring every vector, each vector is linked to its **M most similar vectors** (edges made two-way so every node is reachable). A search walks the graph toward the query using **beam search**: it keeps the `ef` best candidates found so far in two heaps and stops when no remaining candidate can beat the worst kept result. This is the same per-layer search HNSW uses.

**Recall vs work** (`benchmarks/graph_recall.py`; 19,500 Met embeddings, 384-dim, M = 16, 500 held-out queries). **Recall@10** is the fraction of the exact top 10 (from brute force) that the graph search also returns.

| Search | recall@10 | vectors scored / query | ms / query |
|---|---:|---:|---:|
| Brute force | 1.000 | 19,500 | 1.14 |
| Graph, ef = 10 | 0.827 | 374 | 0.22 |
| Graph, ef = 50 | 0.952 | 772 | 0.51 |
| Graph, ef = 200 | 0.983 | 1,904 | 1.29 |

At ef = 50 the graph finds **95% of the true top 10 while scoring 4% of the vectors** (25× less work). The wall-clock gain is smaller because brute force runs in NumPy's C code while beam search is a Python loop; the gap widens as N grows, since brute force always scores all N vectors.

Two limits that full HNSW addresses next: building this graph is O(N²·d), and two-way edges create "hub" nodes (here up to 343 neighbors vs a mean of 25) that slow searches down.

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1. Exact search | `VectorStore`: add, batch add, cosine top-k search, tests, timing | ✅ Done |
| 2. End-to-end demo | Met data loader, embeddings, FastAPI `/search`, search page | ✅ Done |
| 3. Graph index | Each vector linked to its M nearest neighbors; greedy/beam search with `ef`; recall benchmark | ✅ Done |
| 4. HNSW | Multi-layer graph: random layer assignment, top-down search, neighbor selection | 🔨 Next |
| 5. Benchmarks + visualizer | Recall@k and latency vs exact search and FAISS; HNSW search visualization | ⏳ Planned |

Also planned: a custom binary file format for saving and loading the index, plus hybrid (keyword + vector) search.

## Run it locally

Requires Python 3.11+.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-scripts.txt
.venv/bin/pytest -v                                # run the tests
```

To run the search demo, first download `MetObjects.csv` from [metmuseum/openaccess](https://github.com/metmuseum/openaccess) into `data/`, then:

```bash
.venv/bin/python -m scripts.load_met      # → data/met.jsonl (20k records)
.venv/bin/python -m scripts.embed         # → data/met_embeddings.npy
.venv/bin/uvicorn api.main:app            # → http://127.0.0.1:8000
```

## Project structure

```
engine/       core database code: storage, exact search, neighbor graph (HNSW next)
api/          FastAPI server and search page
scripts/      data loading and embedding
benchmarks/   latency and recall experiments
tests/        pytest suite
```

## Tech

Python · NumPy · pytest · FastAPI · sentence-transformers (embeddings only) · FAISS (planned, benchmark baseline only)

## Data

Artwork records come from The Metropolitan Museum of Art's [Open Access dataset](https://github.com/metmuseum/openaccess) (CC0), filtered to public-domain works and reformatted for search. This project is not affiliated with or endorsed by The Met.
