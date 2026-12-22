"""Tune copy preference on dev, then compare on the untouched test split."""
import json
from pathlib import Path

from .infer import load
from .metrics import score
from .model import read


def evaluate():
    folder = Path("artifacts")
    model = load(folder)
    dev, gold = zip(*read("data/splits/dev.json"))
    test, refs = zip(*read("data/splits/test.json"))
    results = {"copy": dict(**score(refs, test), clean_changed=0)}
    for tuned in (False, True):
        name = "sahih" if tuned else "base"
        # Equal weight for a corrupted sentence and its clean counterpart.
        losses = {}
        for margin in range(0, 9):
            pred = model.predict(dev + gold, tuned, margin)
            losses[margin] = score(gold + gold, pred)["errors"]
        margin = min(losses, key=losses.get)
        print(name, losses, "selected", margin, flush=True)
        if tuned:
            model.cfg["margin"] = margin
            (folder / "config.json").write_text(
                json.dumps(model.cfg, ensure_ascii=False, indent=2), "utf8")
        pred = model.predict(test + refs, tuned, margin)
        results[name] = dict(**score(refs, pred[:len(test)]), margin=margin,
                             dev_errors=losses, clean_changed=sum(
                                 a != b for a, b in zip(refs, pred[len(test):])))
        print(results[name], flush=True)
    results["count"] = len(test)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2), "utf8")


if __name__ == "__main__":
    evaluate()
