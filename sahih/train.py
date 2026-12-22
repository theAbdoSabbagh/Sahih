"""Cache frozen states, then fine-tune the prediction transform."""
import argparse
import csv
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn.functional import cross_entropy

from .model import Corrector, read


def features(model, rows):
    sites, labels = [], []
    for text, target in rows:
        ref = target.split()
        if len(ref) != len(text.split()):
            continue
        targets = {m.span(): w for m, w in zip(re.finditer(r"\S+", text), ref)}
        for site in model.sites(text):
            gold = targets.get(site[0])
            if gold in model.ids:
                sites.append(site)
                labels.append(model.ids[gold])
    print(len(sites), "labelled positions", flush=True)
    return (*model.encode(sites), torch.tensor(labels, device=model.device))


def train(cfg, data, output):
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    model = Corrector(cfg)
    print("Training on", model.device, flush=True)
    x, s, y = features(model, read(data / "train.json"))
    vx, vs, vy = features(model, read(data / "dev.json"))
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=cfg["lr"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), "utf8")
    best = float("inf")
    with (output / "loss.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train", "dev"])
        for epoch in range(1, cfg["epochs"] + 1):
            total = torch.zeros((), device=model.device)
            for idx in torch.randperm(len(y), device=model.device).split(cfg["batch"]):
                opt.zero_grad()
                loss = cross_entropy(model(x[idx], s[idx]), y[idx])
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            with torch.no_grad():
                dev = cross_entropy(model(vx, vs), vy).item()
            row = [epoch, total.item() / len(y), dev]
            print(*row, flush=True)
            log.writerow(row)
            f.flush()
            save_file(model.adapter.state_dict(), output / "last.safetensors")
            if dev < best:
                best = dev
                save_file(model.adapter.state_dict(), output / "adapter.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = read("config.json")
    data, output = Path("data/splits"), Path("artifacts")
    if args.smoke:
        from .prepare import prepare
        config.update(train=128, dev=64, test=32, epochs=1)
        data, output = Path("data/smoke"), output / "smoke"
        prepare(config, data)
    train(config, data, output)

