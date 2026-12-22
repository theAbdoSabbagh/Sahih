"""Select keep bias without consulting either test set."""
import json
from pathlib import Path

from .decode import render
from .infer import load
from .metrics import score
from .model import read


def calibrate(folder=Path("artifacts/v2")):
    model = load(folder)
    dev, refs = zip(*read("data/v2/dev.json"))
    texts = dev + refs
    proposals = model.candidates(texts)
    sweep = []
    for i in range(-4, 21):
        margin = i / 4
        predictions = [render(t, e, margin) for t, e in zip(texts, proposals)]
        noisy = score(refs, predictions[:len(dev)])
        clean = score(refs, predictions[len(dev):])
        sweep.append(dict(margin=margin, noisy=noisy, clean=clean,
                          total=noisy["errors"] + clean["errors"]))
    best = min(sweep, key=lambda r: (r["total"], r["clean"]["errors"]))
    print("Selected on development set", best)
    model.cfg["margin"] = best["margin"]
    (folder / "config.json").write_text(json.dumps(model.cfg, ensure_ascii=False, indent=2), "utf8")
    (folder / "sweep.json").write_text(json.dumps(sweep, indent=2), "utf8")


if __name__ == "__main__":
    calibrate()
