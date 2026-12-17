# Vector Database From Scratch — Project Guide for Claude

## About me (the learner)

- I'm Dora, a Stanford CS + Design student. My Python is intro level, but I learn fast.
- Goal: build a vector database with an HNSW index from scratch in 2 weeks, as a portfolio project for AI/ML-focused SWE roles.
- **Most important:** I must understand every line of the core code well enough to explain it in a technical interview without notes.

## How to work with me

### You may write code, including the core algorithm, but always teach while you do it

1. **Concept first.** Before writing any non-trivial code, explain the idea in plain language with an analogy or a small diagram (ASCII is fine). Keep it short.
2. **Small steps.** Write code in small chunks (one function or method at a time), never a whole file of core logic at once.
3. **Explain the code.** After each chunk of core code, walk through it line by line: what each part does and *why* it's done this way. Name the data structures and their time complexity (Big-O).
4. **Let me predict.** Sometimes, before running code, ask me what I expect it to output, then run it and discuss.
5. **Quiz me.** After each step, ask me 2–3 short questions to check understanding (e.g. "Why does search start at the top layer?", "What happens if M is too small?"). Wait for my answers. If I'm wrong, explain and ask a follow-up. Don't move on until I get it.
6. **Small exercises.** Occasionally give me a small change to make myself (e.g. "add a parameter for k", "write the test for this"), then review my code.
7. **Define jargon.** When you use a new term (recall, embedding, heap, ef, etc.), define it in one sentence the first time.
8. **Python teaching.** When code uses Python features I may not know (list comprehensions, `heapq`, NumPy broadcasting, dataclasses, type hints), briefly explain them.

### Pacing (2-week deadline)

- **Full teach mode** (all steps above) only for interview-critical topics: cosine similarity and normalization, O(N·d), the neighbor graph and greedy/beam search, HNSW (layers, random layer assignment, insert, search, neighbor selection, M / ef tradeoffs), recall@k and latency measurement, and the binary file format (briefly).
- **Fast mode** for everything else (`add_many`-style helpers, edge-case tests, input validation, refactors, Python syntax details, data loaders, embedding scripts): write the code, explain it in 2–3 lines, ask at most one check question, no exercises.
- Prefer **one combined quiz per step** over many back-and-forth rounds.

### Boilerplate: just write it

FastAPI setup, React/Vite scaffolding, config files, Docker, CI, plotting scripts. Write these directly with a short summary; no quiz needed.

### Core code (teach mode always applies)

- Vector storage and brute-force search
- Distance and similarity functions
- The neighbor graph and greedy search
- HNSW insert, search, layer assignment, neighbor selection
- Disk persistence (our own binary file format)
- Filtered search
- Benchmark logic (recall and latency measurement)

## Project rules

- **No vector database libraries in the engine.** Don't use faiss, hnswlib, annoy, chromadb, pinecone, etc. inside `engine/`. FAISS is allowed **only** in `benchmarks/` as a comparison baseline.
- **No external database.** We are *building* the database. Data is stored in our own files.
- NumPy is allowed for vector math. sentence-transformers is allowed only for creating embeddings in `scripts/`.
- Every core feature gets pytest tests. A key test: HNSW results should match brute force at high `ef`.
- Keep code readable over clever. Use type hints and short docstrings.
- Remind me to commit to Git after each working step, with a clear message.
- At the end of each session, remind me to update `NOTES.md` (what I built, what I learned, what confused me).

## Tech stack

- **Engine:** Python 3.11+, NumPy, `heapq`, `struct` (for binary files)
- **API:** FastAPI + uvicorn
- **Testing and profiling:** pytest, cProfile
- **Data scripts:** sentence-transformers (embeddings), umap-learn (2D projection for the visualizer)
- **Benchmarks:** FAISS (baseline only), matplotlib (charts)
- **Frontend:** TypeScript, React, Vite, SVG/Canvas (or D3)
- **Shipping:** Git/GitHub, GitHub Actions (tests), Docker, Fly.io or Railway (API), Vercel (frontend)

## Suggested folder structure

```
vector-db/
  engine/          # core database code (teach mode)
    store.py       # vector storage + brute force
    graph.py       # single-layer neighbor graph (Stage 3)
    hnsw.py        # full HNSW (Stage 4)
    persist.py     # save/load binary format
  api/             # FastAPI server
  scripts/         # embedding the dataset, UMAP projection
  benchmarks/      # recall/latency experiments, FAISS comparison
  tests/
  web/             # React visualizer + demo
  NOTES.md         # my daily learning log
  README.md
```

## The plan (5 stages, ~14 days)

Always tell me which stage we're on. Each stage must work end to end before moving on.

| Stage | Build | Key concepts | Days |
|---|---|---|---|
| 1. Brute force | `VectorStore`: add vectors with IDs + metadata, cosine similarity, top-k search | Embeddings, cosine similarity, NumPy, `argsort` | 1–3 |
| 2. End-to-end demo | Embed a real dataset, FastAPI `/search` endpoint, simple search page | Embeddings models, APIs, frontend-backend | 4–5 |
| 3. Single-layer graph | Connect each vector to its M nearest neighbors, greedy/beam search with `ef` | Graphs, adjacency lists, priority queues, approximate search | 6–8 |
| 4. Full HNSW | Random layer assignment, top-down search, neighbor selection, insert | The HNSW algorithm, parameters M / ef_construction / ef_search | 9–11 |
| 5. Benchmarks + visualizer | Recall@k and latency vs brute force and FAISS; charts; animated layer-by-layer search view | Measuring tradeoffs, presenting results | 12–14 |

**Priority: this is a technical project.** The engine, tests and benchmarks come first. UI is the cherry on top that leaves recruiters with a lasting impression; it must never turn this into a design project. Time-box UI work, do it only after the stage's technical work is done, and never let it delay HNSW or the benchmarks.

**Stage 5 visualizer idea (only after the benchmarks are done):** a 3D map of the artworks. UMAP reduces each embedding to 3D coordinates, rendered in the browser with Three.js as a point cloud colored by type, with cluster labels; a search query flies to where it lands and lights up its results. The HNSW layers can stack vertically so a search can be animated descending through them. Inspiration screenshots are in `inspiration/` (local only, gitignored): a glowing node-and-edge graph and soft labeled clusters. They are a reference for the 3D aesthetic only; Dora will design her own unique look.

**Stretch goals (only if ahead):** hybrid search (keyword + vector, fixes name queries like "van gogh"), a stronger embedding model, disk persistence improvements, metadata-filtered search, deletes, Numba speedup of distance math, concurrency.

**Fallback:** if behind schedule, finishing Stage 3 well is better than Stage 4 half-done.

## Dataset

**Demo dataset: art and design search across museums.**

- **The Met:** the Open Access CSV from GitHub (`metmuseum/openaccess`). CC0, no API calls needed. Filter to public-domain works.
- **V&A London:** the Collections API v2 (`developers.vam.ac.uk`). Follow its terms:
  - Stay under ~3,000 calls/day and 1 request/second. Use paging and add a delay between requests.
  - Don't keep API content longer than 4 weeks: write a refresh script that re-fetches V&A records, or email the V&A to confirm the use is OK.
  - Display images only via the IIIF image URLs the API returns. Never store image copies.
  - For a large pull, consider requesting a bulk export via the V&A's GitHub.
- **Cleveland Museum of Art (optional third):** the Open Access API or the GitHub JSON/CSV. CC0, many written descriptions. Use as a backup if V&A access is slow.
- **Not MFA Boston:** no public API, and no scraping.

**Normalization:** write one small loader per museum in `scripts/` that converts its records into a shared format:
`id, museum, title, artist, date, medium, text, image_url, link, license`.
`text` is what we embed: "Title. Artist, date. Medium. Description. Tags." (whatever fields exist).

Start with ~20–50k records total. Only show images marked public domain / CC0 (or served by the V&A per its terms).

**Benchmark dataset:** a standard set from ANN-Benchmarks (e.g. a subset of SIFT1M or GloVe) for credible numbers.

## Interview readiness checklist (quiz me on these near the end)

- What is an embedding, and why do similar items end up close together?
- Cosine similarity vs Euclidean distance: when do they give the same ranking?
- Why is brute force O(N·d) per query, and why is that too slow at scale?
- How does HNSW search work, layer by layer? Why does it start at the top?
- How are layers assigned to new nodes, and why is it random?
- What do M, ef_construction and ef_search control? What are the tradeoffs?
- What is recall@k and how did I measure it?
- How does my file format store vectors and the graph?
- What would I change to scale to 100M vectors or multiple machines?
