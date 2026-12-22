"""Compare compressed checkpoints using development text only."""

import json
from pathlib import Path
from shutil import copyfile

import torch
from safetensors.torch import load_file, save_file

from .decode import load_tagger, render
from .metrics import score
from .model import read
from .tagger import Tagger

MINI = Path("artifacts/v2")
MEDIUM = Path("artifacts/v2-medium")
OUT = Path("artifacts/best")


def export(folder, dest):
    cfg = read(folder / "config.json")
    initial = Tagger(cfg).state_dict()
    state = load_file(folder / "tagger.safetensors")
    for key in state:
        if key.startswith("encoder."):
            state[key] = (state[key] - initial[key]).half()
    save_file(state, dest)
    return cfg


def sweep(model, texts, refs):
    proposed = model.candidates(texts)
    rows = []
    for step in range(-4, 41):
        margin = step / 4
        pred = [render(t, e, margin) for t, e in zip(texts, proposed)]
        noisy = score(refs, pred[: len(refs)])
        clean = score(refs, pred[len(refs) :])
        rows.append(
            {
                "margin": margin,
                "errors": noisy["errors"],
                "matches": noisy["matches"],
                "clean_errors": clean["errors"],
                "changed": len(refs) - clean["matches"],
                "total": noisy["errors"] + clean["errors"],
            }
        )
    return rows


def select():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    small = export(MINI, MINI / "delta.safetensors")
    large = export(MEDIUM, MEDIUM / "delta.safetensors")
    if small["tags"] != large["tags"]:
        raise ValueError("Training vocabularies differ")
    if Path("data/base/vocab.txt").read_bytes() != Path("data/medium/vocab.txt").read_bytes():
        raise ValueError("Backbones require identical WordPiece vocabularies")
    dev, refs = zip(*read("data/v2/dev.json"))
    trials = {}
    for share in (0, 0.25, 0.5, 1):
        cfg = dict(
            small if share == 1 else large, delta=True, mini_share=0 if share == 1 else share
        )
        primary = MINI if share == 1 else MEDIUM
        copyfile(primary / "delta.safetensors", OUT / "primary.safetensors")
        if 0 < share < 1:
            copyfile(MINI / "delta.safetensors", OUT / "mini.safetensors")
        model = load_tagger(OUT, cfg)
        trials[share] = sweep(model, dev + refs, refs)
        print(share, min(trials[share], key=lambda r: r["total"]), flush=True)
        del model
    share, best = min(
        ((s, r) for s, rows in trials.items() for r in rows),
        key=lambda pair: (pair[1]["total"], pair[1]["changed"]),
    )
    # Target at most 1% changed clean references on development data.
    careful = min(
        (
            r
            for r in trials[share]
            if r["changed"] <= len(refs) // 100 and r["margin"] >= best["margin"]
        ),
        key=lambda r: (r["errors"], r["changed"]),
    )
    primary = MINI if share == 1 else MEDIUM
    copyfile(primary / "delta.safetensors", OUT / "primary.safetensors")
    cfg = dict(
        small if share == 1 else large,
        delta=True,
        mini_share=0 if share == 1 else share,
        margin=best["margin"],
        balanced=best["margin"],
        careful=careful["margin"],
    )
    for path, data in [(OUT / "config.json", cfg), (MINI / "selection.json", trials)]:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf8")
    print("Selected", share, best, careful)


if __name__ == "__main__":
    select()
