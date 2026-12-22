"""Build reproducible v2 charts from aggregate counts, without shipping raw text."""

import csv
import json
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("reports/v2")
MODELS = {
    "copy": "Copy",
    "base_mini": "Frozen Mini",
    "base_medium": "Frozen Medium",
    "v1": "Sahih v1",
    "careful": "v2 careful",
    "balanced": "v2 balanced",
}
COLORS = ["#a4acb6", "#70849b", "#405c78", "#bc5724", "#439d87", "#00634f"]


def losses():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for ax, name, src in zip(axes, ("Mini", "Medium"), ("v2", "v2-medium")):
        log = OUT / f"{name.lower()}.csv"
        copyfile(Path("artifacts") / src / "loss.csv", log)
        with log.open() as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(r["epoch"]) for r in rows]
        for key, label, color in zip(
            ("train", "dev"), ("Training", "Development"), ("#bc5724", "#00634f")
        ):
            ax.plot(epochs, [float(r[key]) for r in rows], marker="o", label=label, color=color)
        ax.set(title=name, xticks=epochs, xlabel="Epoch", ylabel="Weighted cross-entropy")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "loss.png", dpi=160)


def scores():
    for file in ("scores.json", "selection.json"):
        copyfile(Path("artifacts/v2") / file, OUT / file)
    data = json.loads((OUT / "scores.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout="constrained")
    for row, split, name in zip(axes, ("test", "fresh"), ("Original", "Fresh")):
        for ax, field, title in zip(row, ("wer", "exact"), ("Word error ↓", "Exact match ↑")):
            values = [data[split][k][field] for k in MODELS]
            bars = ax.barh(list(MODELS.values()), values, color=COLORS, height=0.68)
            ax.bar_label(bars, fmt="%.2f%%", padding=4)
            ax.set(xlim=(0, max(values) * 1.26), title=f"{name}  /  {title}")
            ax.invert_yaxis()
            ax.spines[:].set_visible(False)
            ax.set_xticks([])
            ax.tick_params(length=0)
    fig.savefig(OUT / "scores.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    losses()
    scores()
