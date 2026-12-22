"""Benchmark against copy, frozen masked-LM baselines, and the calibrated v1."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from .infer import load
from .metrics import score
from .model import Corrector, read

RUN = Path("artifacts/v2")
TESTS = ("test", "fresh")


def pairs(name):
    return tuple(zip(*read(f"data/v2/{name}.json")))


def measure(texts, refs, outputs):
    pred, clean = outputs[: len(texts)], outputs[len(texts) :]
    result = score(refs, pred)
    result["clean_changed"] = sum(x != y for x, y in zip(refs, clean))
    result["improved"] = result["worsened"] = 0
    distances = []
    for src, ref, hyp in zip(texts, refs, pred):
        before = Levenshtein.distance(src.split(), ref.split())
        after = Levenshtein.distance(hyp.split(), ref.split())
        result["improved"] += int(after < before)
        result["worsened"] += int(after > before)
        distances.append(after)
    return result, distances


def baselines():
    torch.set_num_threads(4)
    legacy = load(Path("artifacts"))
    results = {}
    for name in TESTS:
        src, refs = pairs(name)
        copy, _ = measure(src, refs, src + refs)
        v1, distances = measure(src, refs, legacy.predict(src + refs, margin=legacy.cfg["margin"]))
        results[name] = {"copy": copy, "v1": v1, "v1_distances": distances}
        print(name, "v1", v1, flush=True)
    dev, gold = pairs("dev")
    for size in ("mini", "medium"):
        model = Corrector(dict(legacy.cfg, backbone=size)).eval()
        ranked = model.rank(dev + gold, tuned=False)
        margins = range(9)
        margin = min(
            margins, key=lambda m: score(gold + gold, model.decode(dev + gold, ranked, m))["errors"]
        )
        for name in TESTS:
            src, refs = pairs(name)
            pred = model.predict(src + refs, tuned=False, margin=margin)
            stats, _ = measure(src, refs, pred)
            results[name]["base_" + size] = dict(stats, margin=margin)
            print(name, size, stats, flush=True)
    (RUN / "baselines.json").write_text(json.dumps(results), "utf8")


def interval(previous, current, refs):
    # Paired sentence bootstrap of absolute reduction in WER (percentage points).
    rng = np.random.default_rng(42)
    diffs = np.asarray(previous) - np.asarray(current)
    words = np.asarray([len(r.split()) for r in refs])
    sample = rng.integers(len(refs), size=(2000, len(refs)), dtype=np.int32)
    gains = 100 * diffs[sample].sum(1) / words[sample].sum(1)
    return np.percentile(gains, [2.5, 97.5]).tolist()


def evaluate():
    results = read(RUN / "baselines.json")
    model = load(Path("artifacts/best"))
    for name in TESTS:
        src, refs = pairs(name)
        previous = results[name].pop("v1_distances")
        for mode in ("balanced", "careful"):
            pred = model.predict(src + refs, margin=model.cfg[mode])
            stats, distances = measure(src, refs, pred)
            stats["wer_gain_ci95"] = interval(previous, distances, refs)
            results[name][mode] = stats
            print(name, mode, stats, flush=True)
    (RUN / "scores.json").write_text(json.dumps(results, indent=2), "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", action="store_true")
    if parser.parse_args().baselines:
        baselines()
    else:
        evaluate()
