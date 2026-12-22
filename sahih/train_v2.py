"""End-to-end Arabic edit tagger training."""

import argparse
import csv
import json
import random
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy
from transformers import get_linear_schedule_with_warmup

from .edits import vocabulary
from .prepare_v2 import prepare
from .tagger import Tagger


def train(cfg, data, out):
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((data / "train.json").read_text("utf8"))
    dev = json.loads((data / "dev.json").read_text("utf8"))
    cfg["tags"] = vocabulary(rows, cfg["min_count"])
    print(device, "bf16", amp, "classes", len(cfg["tags"]), flush=True)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf8")
    model = Tagger(cfg).to(device)
    clean = random.sample(rows, int(len(rows) * cfg.get("clean_fraction", 0)))
    rows.extend((target, target) for _, target in clean)
    batches = list(model.features(rows))
    valid = list(model.features([(x, y) for x, y in dev if len(x.split()) == len(y.split())]))
    print("Batches", len(batches), len(valid), flush=True)
    weights = torch.full((len(cfg["tags"]),), float(cfg["edit_weight"]), device=device)
    weights[0] = 1
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": cfg["lr"]},
            {"params": model.head.parameters(), "lr": cfg["head_lr"]},
        ],
        fused=device == "cuda",
    )
    steps = len(batches) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(opt, int(steps * 0.06), steps)

    def run(split, training):
        model.train(training)
        total = torch.zeros((), device=device)
        count = torch.zeros((), device=device)
        for x, y in split:
            x, y = x.to(device), y.to(device).flatten()
            with (
                torch.set_grad_enabled(training),
                torch.autocast(device, torch.bfloat16, enabled=amp),
            ):
                logits = model(x).flatten(0, 1)
                loss = cross_entropy(logits, y, weight=weights, reduction="sum")
                n = (y == 0).sum() + (y > 0).sum() * cfg["edit_weight"]
            if training:
                opt.zero_grad(set_to_none=True)
                (loss / n.clamp_min(1)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                scheduler.step()
            total += loss.detach()
            count += n
        return (total / count).item()

    best = float("inf")
    with (out / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train", "dev"])
        for epoch in range(1, cfg["epochs"] + 1):
            random.shuffle(batches)
            loss = run(batches, True)
            val = run(valid, False)
            print(epoch, loss, val, flush=True)
            writer.writerow([epoch, loss, val])
            f.flush()
            save_file(model.state_dict(), out / "last.safetensors")
            if val < best:
                best = val
                save_file(model.state_dict(), out / "tagger.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--medium", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path("medium.json" if args.medium else "v2.json").read_text("utf8"))
    name = "smoke-v2" if args.smoke else "v2"
    folder = Path("data") / name
    if args.smoke:
        config.update(seed=42, train=512, dev=64, test=32, fresh=32, epochs=1, min_count=2)
        prepare(config, folder)
    train(config, folder, Path("artifacts") / (name + ("-medium" if args.medium else "")))
