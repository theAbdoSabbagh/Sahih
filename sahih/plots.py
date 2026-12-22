"""Render publication figures from the latest local run."""
import csv
import json
from pathlib import Path
from shutil import copyfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot():
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    for name in ("loss.csv", "metrics.json"):
        copyfile(Path("artifacts") / name, reports / name)
    with (reports / "loss.csv").open() as f:
        rows = list(csv.DictReader(f))
    metrics = json.loads((reports / "metrics.json").read_text())
    colors = ["#728396", "#cb602b", "#007568"]
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for key, label, color in zip(["train", "dev"], ["Training", "Development"], colors[1:]):
        ax.plot([int(r["epoch"]) for r in rows], [float(r[key]) for r in rows],
                marker="o", color=color, label=label)
    ax.set(xlabel="Epoch", ylabel="Cross-entropy (nats)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(reports / "loss.png", dpi=160)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, field, title in zip(axes, ["wer", "exact"], ["Word error ↓", "Exact match ↑"]):
        values = [metrics[k][field] for k in ["copy", "base", "sahih"]]
        bars = ax.bar(["Copy", "Base", "Sahih"], values, color=colors, width=.65)
        ax.bar_label(bars, fmt="%.2f%%", padding=3)
        ax.set(ylim=(0, max(values) * 1.22), title=title)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.set_yticks([])
    fig.savefig(reports / "results.png", dpi=160)


if __name__ == "__main__":
    plot()
