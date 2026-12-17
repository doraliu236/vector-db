# Learning log

## Day 1 — 2026-12-15/16 (Stage 1: brute force)

**What I built:**

- `VectorStore` creates a NumPy array, with `dim` indicating how many columns it has.
- I helped write `_normalize` so `add` and `search` can use the same method. This matters in SWE: don't repeat logic, in case you change one part without changing the other and cause an unexpected bug that's hard to track down. Now both `add` and `search` call `_normalize` to normalize the vector.

**What I learned:**

- Normalizing at the start is useful so you don't have to normalize when searching and comparing.
- `argsort(scores)` gives positions from smallest to biggest. Since we want the closest vector first, we reverse the order by using `-scores`.
- DRY = Don't Repeat Yourself.

**What confused me:**

- `return` needs to be placed at the end so the other code in the function runs. Functions like `add` just add something, so they return `None` and no `return` line is needed.

*Other things that tripped me up (from the session):*

- **Off-by-one:** I thought the first item goes to row 1. `len([])` is 0 and Python counts from 0, so the first row is row 0.
- **Cosine by hand:** I got `[1,0]` vs `[-1,0]` (it's -1, opposite) and `[1,1]` vs `[2,2]` (it's 1, same direction) wrong. Cosine only cares about direction, not length.
- **Search order:** I thought the best match came last. `argsort(-scores)` makes `search` return best first, worst last.
- **The argsort example:** argsort returns *row numbers*, not scores, and we need row numbers to look up IDs and metadata.
- **Why DRY:** I first thought repeated code wastes compute. It doesn't (each vector is still normalized once). The real problem is that the two copies can drift apart when one gets changed.
- **Reading a traceback:** the line where it crashes isn't always where the bug is. Ask "where did this bad value come from?"
- **`sorted(x)` vs `x.sort()`:** `sorted` is a standalone function that returns a new list; lists have no `.sorted` method.
- **`NameError`:** a variable must be created before a line uses it (Python runs top to bottom).

## Day 2 — 2026-12-17 (Stage 1 finished, Stage 2 done)

**What I built:**

- `add_many`: adds a whole batch at once and grows the matrix only one time. It's faster than calling `add` repeatedly, because every `vstack` copies the entire matrix (calling `add` N times means O(N²) copying). `add` now just calls `add_many` with a batch of one (DRY).
- Edge-case tests for unexpected inputs: empty store, k bigger than the store, wrong dimension, zero vectors, duplicate IDs. 13 tests total now.
- Timing check: search time grows **linearly** with N. 10× more vectors makes each search about 10× slower (0.08 ms at 1k vectors, 6.39 ms at 100k, dim 384). That's O(N·d) showing up in real numbers.
- Stage 2 pipeline: the Met loader turns the CSV into records → the embedding model turns each record's text into a vector → `add_many` loads them into my `VectorStore` → the FastAPI `/search` endpoint embeds the query and returns the top matches → the search page shows them. 20,000 public-domain artworks searchable by meaning.
- Search page UI: navy/cyan colors and a light/dark toggle.
- Git workflow: branch → commit → push → pull request → merge into `main` (PRs #1–#3).

**What I learned:**

- **Atomicity:** an operation either finishes completely or changes nothing, never half-done. `add_many` checks every input before storing anything, so a bad batch leaves the store untouched. (The "A" in ACID.)
- **Embedding model:** a neural network trained on huge numbers of sentence pairs that turns text into a vector (384 numbers for our model). Training pulled matching sentences' vectors together and pushed unrelated ones apart, so similar meaning ends up as nearby positions.
- **Same model for artworks and queries:** each model builds its own "map", so vectors are only comparable if they come from the same model. Otherwise the scores are meaningless.
- **Semantic vs keyword search:** keyword search matches the exact same words; semantic search matches meaning. Example: "Perils of the Sea" ranked high for "stormy sea with ships".
- **API (Application Programming Interface):** a set of rules for how one program asks another for something. Our server's API has endpoints like `GET /search?q=...&k=10`.
- **JSON:** a plain-text format for structured data (labels and values, like a Python dict) that any program can read. Our API answers in JSON.
- **Load the model once at startup:** loading it takes seconds (about 90 MB of weights from disk). Keeping it in memory means each search only does the fast part (~0.1 s) instead of reloading every time.

**What confused me (and the answers):**

- **What FastAPI does:** it's a Python library that turns ordinary functions into web endpoints. `@app.get("/search")` above a function means "run this when someone visits /search". FastAPI reads the query parameters (`q`, `k`), checks them (e.g. k must be 1–100), calls my function, and sends the result back as JSON.
- **What an API and JSON are:** the API is the *conversation* between programs; JSON is the *language* the answer is written in.
- **Which neural network we use:** `all-MiniLM-L6-v2`, a small **transformer** (the same family of model architecture as ChatGPT, but tiny: 6 layers, about 22 million parameters). It was made by shrinking a bigger model (*distillation*), then trained on over a billion sentence pairs to put matching pairs close together. It turns each word piece into a vector, then averages them into one 384-number vector for the whole text (*mean pooling*).
