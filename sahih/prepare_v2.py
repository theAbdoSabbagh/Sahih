"""Extend the v1 split without exposing new test pairs to either model."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from .download import dataset
from .prepare import split


def prepare(cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    # Keep the original shuffle and selection order, including v1's training prefix.
    groups = dict(split(cfg))
    seen = {s for rows in groups.values() for pair in rows for s in pair}
    table = pq.read_table(dataset("validation"), columns=["text", "correct_text"])
    pool = list(zip(*[col.to_pylist() for col in table.columns]))
    random.Random(cfg["seed"] + 1).shuffle(pool)
    fresh = []
    for pair in pool:
        x, y = (" ".join(s.split()) for s in pair)
        if x != y and x not in seen and y not in seen:
            fresh.append((x, y))
            seen.update((x, y))
        if len(fresh) == cfg["fresh"]:
            break
    if len(fresh) != cfg["fresh"]:
        raise ValueError("Not enough disjoint validation pairs")
    groups["fresh"] = fresh
    for name, rows in groups.items():
        print(name, len(rows))
        (folder / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    prepare(json.loads(Path("v2.json").read_text("utf8")), Path("data/v2"))
