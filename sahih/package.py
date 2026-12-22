"""Stage only the selected adapter, calibration, card and licenses."""
import json
from pathlib import Path
from shutil import copyfile


def package():
    folder = Path("artifacts")
    if "margin" not in json.loads((folder / "config.json").read_text("utf8")):
        raise ValueError("Run python -m sahih.evaluate before packaging")
    out = folder / "release"
    out.mkdir(exist_ok=True)
    files = {
        "adapter.safetensors": folder / "adapter.safetensors",
        "config.json": folder / "config.json",
        "README.md": Path("MODEL_CARD_V1.md"),
        "LICENSE": Path("LICENSE"),
        "THIRD_PARTY_LICENSE": Path("THIRD_PARTY_LICENSE"),
    }
    if set(p.name for p in out.iterdir()) - files.keys():
        raise ValueError("Unexpected release files. Inspect artifacts/release before uploading.")
    for dest, src in files.items():
        copyfile(src, out / dest)
    print(out.resolve())


if __name__ == "__main__":
    package()
