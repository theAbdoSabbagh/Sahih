"""Load just the frozen base and the selected Sahih adapter."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import Corrector, read


def load(folder=Path("artifacts")):
    torch.set_num_threads(4)
    model = Corrector(read(folder / "config.json"))
    model.adapter.load_state_dict(load_file(folder / "adapter.safetensors"))
    return model.eval()


def correct(model, text):
    return model.predict([text], margin=model.cfg.get("margin", 0))[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--folder", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    model = load(args.folder)
    for sentence in args.texts:
        print(correct(model, sentence))
