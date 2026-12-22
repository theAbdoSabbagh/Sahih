"""Fetch immutable upstream revisions. Reuse the local cache on subsequent runs."""
from pathlib import Path
from urllib.request import urlretrieve

BASE = "asafaya/bert-mini-arabic"
DATA = "alsubari/arabic-grammar-errors"
MODEL_REV = "aa66a0dafdb30f08882b4f0603a81c74af3d7ba1"
DATA_REV = "a864d405dff4513e2da3050c763225a098b87f81"


def fetch(repo, rev, name, folder):
    path = Path("data", folder, Path(name).name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Fetching", name, flush=True)
        temp = path.with_suffix(".part")
        urlretrieve(f"https://huggingface.co/{repo}/resolve/{rev}/{name}", temp)
        temp.replace(path)
    return path


def base():
    for name in ("config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors"):
        fetch(BASE, MODEL_REV, name, "base")


def dataset(split):
    return fetch("datasets/" + DATA, DATA_REV, f"data/{split}-00000-of-00001.parquet", "raw")


if __name__ == "__main__":
    for split in ("train", "validation"):
        dataset(split)
    base()

MEDIUM = "asafaya/bert-medium-arabic"
MEDIUM_REV = "231aafad19edf94428ab270742008ca5bd334e8e"


def medium():
    for name in ("config.json", "vocab.txt", "tokenizer_config.json", "model.safetensors"):
        fetch(MEDIUM, MEDIUM_REV, name, "medium")
