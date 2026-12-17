"""Embed each record's `text` with a sentence-transformers model.

Run: .venv/bin/python -m scripts.embed [--input data/met.jsonl]
Output: data/<name>_embeddings.npy, a float32 matrix with one row per line of the input file.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # 384 dimensions; queries must use this same model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/met.jsonl"))
    args = parser.parse_args()

    with args.input.open(encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f]

    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True)
    vectors = vectors.astype(np.float32)

    out = args.input.with_name(f"{args.input.stem}_embeddings.npy")
    np.save(out, vectors)
    print(f"saved {vectors.shape} to {out}")


if __name__ == "__main__":
    main()
