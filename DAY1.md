# Day 1 checklist — Stage 1 begins

Goal for today: set up the project and get a tiny brute-force vector search working that you fully understand.

## 1. Setup (about 45 min)

- [ ] Install Python 3.11+, Git, VS Code, Node.js, and Claude Code
- [ ] Create a folder `vector-db` and a GitHub repo with the same name
- [ ] Put `CLAUDE.md` (and this file) in the folder
- [ ] Create a virtual environment: `python -m venv .venv`, then activate it
- [ ] `pip install numpy pytest`
- [ ] Create the folders: `engine/`, `tests/`, `scripts/`, `benchmarks/`, `api/`, `web/`
- [ ] Create an empty `NOTES.md`
- [ ] First commit: "Project setup"

## 2. Python warm-up (about 1 hr, with Claude Code)

Ask Claude to give you short exercises on:

- [ ] Lists, dictionaries, sets
- [ ] Writing a simple class with `__init__` and methods
- [ ] NumPy: creating arrays, `np.dot`, `np.linalg.norm`, `np.argsort`

## 3. Concepts (about 30 min)

Ask Claude to teach you, then explain each back in your own words:

- [ ] What a vector embedding is
- [ ] Cosine similarity, and why we normalize vectors
- [ ] What "top-k nearest neighbors" means

## 4. Build: brute-force VectorStore (about 2 hr)

Start Claude Code with:

> "Read CLAUDE.md. We're starting Stage 1. Teach me, then help me build a `VectorStore` class in `engine/store.py`, one method at a time, with explanations and quizzes."

- [ ] `add(id, vector, metadata)`: store a vector
- [ ] `cosine_similarity(a, b)`
- [ ] `search(query, k)`: compare against every vector, return the top k
- [ ] Try it with 5 hand-made 3D vectors where you can predict the answer
- [ ] Write 2–3 pytest tests (e.g. the closest vector to itself is itself)
- [ ] Commit: "Brute-force vector search"

## 5. End of day (10 min)

- [ ] Write in `NOTES.md`: what I built, what I learned, what confused me
- [ ] Ask Claude for a 3-question recap quiz on today's concepts

**Done when:** you can explain, without looking, how your `search` function finds the top k results and why it gets slow with millions of vectors.
