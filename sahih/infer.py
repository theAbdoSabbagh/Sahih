"""Load Sahih v2 or an explicit v1 adapter folder."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Corrector, read


def load(folder=None):
    if folder is None:
        folder = Path(".") if Path("primary.safetensors").is_file() else Path("artifacts/best")
    torch.set_num_threads(4)
    cfg = read(folder / "config.json")
    if cfg.get("version") == 2:
        from .decode import load_tagger

        return load_tagger(folder, cfg)
    model = Corrector(cfg)
    model.adapter.load_state_dict(load_file(folder / "adapter.safetensors"))
    return model.eval()


def correct(model, text, mode="balanced"):
    margin = model.cfg.get(mode, model.cfg.get("margin", 0))
    return model.predict([text], margin=margin)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--mode", choices=["balanced", "careful"], default="balanced")
    args = parser.parse_args()
    model = load(args.folder)
    for sentence in args.texts:
        print(correct(model, sentence, args.mode))
