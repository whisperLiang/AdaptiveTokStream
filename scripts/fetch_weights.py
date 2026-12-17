"""Prepare the locked upstream official AdapTok weights."""

import argparse
import shutil
from pathlib import Path

from sumi.backends.upstream import (
    ROOT,
    activate,
    upstream_import,
)


def _fetch_adaptok(root: Path) -> Path:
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
    return root.resolve()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("adaptok",), default="adaptok")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or ROOT / "artifacts/weights/AdapTok"
    print(_fetch_adaptok(out))


if __name__ == "__main__":
    main()
