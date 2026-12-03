"""Prepare the locked upstream SF-AdapTok or official AdapTok weights."""

import argparse
import shutil
from pathlib import Path

from adaptivetokstream.backends.upstream import (
    ROOT,
    SF_ADAPTOK_SHA256,
    activate,
    upstream_import,
    verify_hash,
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


def _fetch_sf_adaptok(root: Path, source: Path | None) -> Path:
    dest = root / "sf-adaptok.pt" if root.suffix != ".pt" else root
    if dest.is_file():
        verify_hash(dest, SF_ADAPTOK_SHA256)
        return dest.resolve()
    if source is None:
        raise ValueError("supply --source pointing to the frozen sf-adaptok.pt checkpoint")
    src = source / "sf-adaptok.pt" if source.is_dir() else source
    verify_hash(src, SF_ADAPTOK_SHA256)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".pt.partial")
    shutil.copyfile(src, temp)
    temp.replace(dest)
    verify_hash(dest, SF_ADAPTOK_SHA256)
    return dest.resolve()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=("adaptok", "sf_adaptok"), default="adaptok")
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.family == "sf_adaptok":
        out = args.output or ROOT / "artifacts/weights/SF-AdapTok"
        print(_fetch_sf_adaptok(out, args.source))
        return
    out = args.output or ROOT / "artifacts/weights/AdapTok"
    print(_fetch_adaptok(out))


if __name__ == "__main__":
    main()
