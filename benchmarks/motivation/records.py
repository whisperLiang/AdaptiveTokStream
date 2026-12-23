"""Freeze inputs before measuring. Results commit atomically after validation."""

import csv
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from .config import CAL, FRAME_COUNT, VIDEOS

FRAME_TABLE = "fig2a_mismatch.csv"
EVENT_TABLE = "fig2a_events.csv"
THROUGHPUT_TABLE = "fig2b_throughput.csv"
MANIFEST = Path("artifacts/dynamic_streaming_eval/manifests/video_cohorts.json")


class Missing(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Missing(why)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashes(paths):
    return {os.path.relpath(p): digest(p) for p in sorted(paths)}


def write(p, data):
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(p)


def read(p):
    return json.loads(p.read_bytes())


def freeze(p, data):
    value = json.loads(json.dumps(data))
    if p.exists():
        if read(p) != value or p.with_suffix(".sha256").read_text().strip() != digest(p):
            raise ValueError(f"input/config change: use a new --run-id ({p})")
    else:
        write(p, value)
        p.with_suffix(".sha256").write_text(digest(p) + "\n")
    return digest(p)


def table(path, rows):
    if not rows:
        raise ValueError(f"no observations for {path.name}")
    with path.open("w", newline="") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(),
            1,
            mtime=0,
        )
    )
    tmp.replace(path)


def load(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def job_folder(root, block, method):
    return root / "sessions" / f"{block['video']}-{block['drop']}-{block['seed']}" / method


def success(directory, plan):
    marker = directory / "done.json"
    if not marker.exists():
        return False
    completed = read(marker)
    require(
        completed["plan"] == plan and digest(directory / completed["file"]) == completed["sha256"],
        "modified trial",
    )
    return True


def video(data, name):
    from sumi.media import read_prepared

    item = data[name]
    obj = read_prepared(Path(item["path"]))
    if (obj.width, obj.height, obj.fps, len(obj.frames), obj.metadata["frames_sha256"]) != (
        1920,
        1080,
        30,
        item["frames"],
        item["frames_sha256"],
    ):
        raise ValueError(name)
    return obj.frames


def audit(root):
    doc = read(MANIFEST)
    data = {
        row["name"]: row
        for row in doc["calibration"] + doc["streaming_test"]
        if row["name"] in (*VIDEOS, CAL)
    }
    for name in (CAL, *VIDEOS):
        if len(video(data, name)) < (32 if name == CAL else FRAME_COUNT):
            raise ValueError(name)

    def run(*args):
        return subprocess.check_output(args, text=True).strip()

    import av
    import cv2
    import numpy
    import torch

    weights = [
        *Path("third_party/grace/models/grace").glob("*_freeze.model"),
        *Path("artifacts/weights/swift_restored").glob("*/*.pt"),
    ]
    if len(weights) != 15:
        raise ValueError("expected four Swift and eleven GRACE weights")
    freeze(
        root / "inputs.json",
        dict(
            data=data,
            weights=hashes(weights),
            cohort=digest(MANIFEST),
            meta=hashes(Path(r["path"]) / "video.json" for r in data.values()),
            branch=run("git", "branch", "--show-current"),
            head=run("git", "rev-parse", "HEAD"),
            modules=run("git", "submodule", "status"),
            python=sys.version,
            exe=sys.executable,
            packages=dict(
                torch=torch.__version__,
                cv=cv2.__version__,
                numpy=numpy.__version__,
                av=av.__version__,
            ),
            driver=run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
            cpu=platform.processor(),
            kernel=platform.release(),
        ),
    )
    if not (root / "environment.json").exists():
        write(
            root / "environment.json",
            dict(
                status=run("git", "status", "--short"),
                diff=run("git", "diff", "--stat"),
                cpu=run("lscpu"),
                gcc=run("gcc", "--version"),
                gpu=run("nvidia-smi"),
                deps=run("uv", "pip", "freeze", "--python", sys.executable).splitlines(),
            ),
        )
    print(
        "Verified video inputs, weights and environment", digest(root / "inputs.json"), flush=True
    )
    return data
