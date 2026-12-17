"""Convert the Met's open-access CSV into our shared record format (JSON Lines).

Run: .venv/bin/python -m scripts.load_met [--limit 20000]
Input:  data/MetObjects.csv   (from github.com/metmuseum/openaccess, CC0)
Output: data/met.jsonl        (one JSON record per line)
"""

import argparse
import csv
import json
import random
from pathlib import Path

CSV_PATH = Path("data/MetObjects.csv")
OUT_PATH = Path("data/met.jsonl")


def split_pipes(value: str) -> list[str]:
    """The Met stores multiple values like 'A|B|B'; return unique, non-empty parts in order."""
    parts = [p.strip() for p in value.split("|")]
    return list(dict.fromkeys(p for p in parts if p))


def build_text(title: str, artist: str, date: str, medium: str, extras: list[str], tags: list[str]) -> str:
    """'Title. Artist, date. Medium. Extras. Tags.' using whichever fields exist."""
    pieces = [title]
    who_when = ", ".join(p for p in [artist, date] if p)
    pieces += [who_when, medium, ", ".join(extras), ", ".join(tags)]
    return ". ".join(p for p in pieces if p) + "."


def to_record(row: dict[str, str]) -> dict[str, str] | None:
    """Turn one CSV row into a shared-format record, or None if it doesn't qualify."""
    if row.get("Is Public Domain") != "True":
        return None
    title = row.get("Title", "").strip()
    tags = split_pipes(row.get("Tags", ""))
    if not title or not tags:
        return None  # untitled or untagged records give embeddings little to work with

    artist = ", ".join(split_pipes(row.get("Artist Display Name", "")))
    date = row.get("Object Date", "").strip()
    medium = row.get("Medium", "").strip()
    extras = [row.get(c, "").strip() for c in ("Object Name", "Culture", "Classification")]
    extras = list(dict.fromkeys(e for e in extras if e and e.lower() != title.lower()))

    return {
        "id": f"met-{row['Object ID']}",
        "museum": "The Met",
        "title": title,
        "artist": artist,
        "date": date,
        "medium": medium,
        "text": build_text(title, artist, date, medium, extras, tags),
        "image_url": "",  # the CSV has no image links; added in a later stage
        "link": row.get("Link Resource", "").strip(),
        "license": "CC0",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20_000, help="max records to keep")
    args = parser.parse_args()

    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        records = [r for r in map(to_record, csv.DictReader(f)) if r]
    print(f"{len(records):,} qualifying records")

    random.Random(0).shuffle(records)  # fixed seed: same sample every run
    records = sorted(records[: args.limit], key=lambda r: int(r["id"].removeprefix("met-")))

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records):,} records to {OUT_PATH}")


if __name__ == "__main__":
    main()
