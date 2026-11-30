"""Prepare the locked official AdapTok Hugging Face snapshot."""

import argparse
import shutil
from pathlib import Path

from adaptivetokstream.backends.upstream import ROOT, activate, upstream_import


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/weights/AdapTok")
    args = p.parse_args()
    root = args.output
    activate("adaptok")
    adapter = upstream_import("baselines.adaptok.model_adapter")
    names = ("config.json", "model.safetensors")
    if all((root / filename).is_file() for filename in names):
        adapter.verified_checkpoint(root)
    else:
        source, _ = adapter.verified_checkpoint()
        root.mkdir(parents=True, exist_ok=True)
        for name in names:
            dest = root / name
            if dest.exists():
                continue
            temp = root / (name + ".partial")
            shutil.copyfile(source / name, temp)
            temp.replace(dest)
        adapter.verified_checkpoint(root)
    print(root.resolve())


if __name__ == "__main__":
    main()
