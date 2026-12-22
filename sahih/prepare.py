"""Reserve unseen sentence pairs before constructing token-level training examples."""
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from .download import dataset


def split(cfg):
    rng = random.Random(cfg["seed"])
    seen = set()
    for part in ("test", "dev", "train"):
        upstream = "validation" if part == "test" else "train"
        table = pq.read_table(dataset(upstream), columns=["text", "correct_text"])
        rows = list(zip(*[col.to_pylist() for col in table.columns]))
        rng.shuffle(rows)
        selected = []
        for pair in rows:
            source, target = (" ".join(s.split()) for s in pair)
            if source in seen or target in seen or source == target:
                continue
            if part == "train" and len(source.split()) != len(target.split()):
                continue
            seen.update((source, target))
            selected.append((source, target))
            if len(selected) == cfg[part]:
                break
        if len(selected) != cfg[part]:
            raise ValueError(f"Too few unique rows for {part}")
        yield part, selected


def prepare(cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for part, rows in split(cfg):
        print(part, len(rows), flush=True)
        (folder / f"{part}.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    prepare(json.loads(Path("config.json").read_text("utf8")), Path("data/splits"))
