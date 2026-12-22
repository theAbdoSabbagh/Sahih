"""Create a dedicated Hub directory containing only selected deltas and metadata."""

import hashlib
import json
from pathlib import Path
from shutil import copyfile


def package():
    src, out = Path("artifacts/best"), Path("artifacts/release-v2")
    cfg = json.loads((src / "config.json").read_text("utf8"))
    if not cfg.get("delta") or "careful" not in cfg:
        raise ValueError("Run sahih.select_v2 before staging")
    files = {
        "README.md": Path("MODEL_CARD.md"),
        "LICENSE": Path("LICENSE"),
        "THIRD_PARTY_LICENSE": Path("THIRD_PARTY_LICENSE"),
        "config.json": src / "config.json",
        "primary.safetensors": src / "primary.safetensors",
    }
    if cfg["mini_share"]:
        files["mini.safetensors"] = src / "mini.safetensors"
    out.mkdir(exist_ok=True, parents=True)
    if {p.name for p in out.iterdir()} - files.keys() - {"SHA256SUMS"}:
        raise ValueError("Unexpected files in artifacts/release-v2. Inspect before uploading.")
    checksums = []
    for filename, path in files.items():
        dest = out / filename
        copyfile(path, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        checksums.append(f"{digest}  {filename}")
    (out / "SHA256SUMS").write_text("\n".join(checksums) + "\n", "ascii", newline="\n")
    print(out.resolve())


if __name__ == "__main__":
    package()
