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
