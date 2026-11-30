"""Export the audited upstream clips without opening any sealed Test pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from common.inputs import inputs
from numpy.lib.format import open_memmap


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export(reader, clip, folder):
    metadata = clip.manifest(reader)
    folder.mkdir(parents=True, exist_ok=True)
    frames_path = folder / "frames.npy"
    temp = folder / "frames.tmp.npy"
    frames = open_memmap(temp, "w+", np.uint8, (clip.length, 3, 1080, 1920))
    for i in range(clip.length):
        frames[i] = reader.read(clip.split, clip.video, i + clip.start).numpy()
    del frames
    temp.replace(frames_path)
    pts = [round(row["timestamp_seconds_nominal"] * 1_000_000) for row in metadata["frames"]]
    metadata.update(width=1920, height=1080, length=len(pts), pts_us=pts,
                    frames_sha256=digest(frames_path))
    (folder / "video.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--cohort", choices=("calibration", "validation", "long"), required=True)
    args = p.parse_args()
    reader, plans = inputs()
    videos = {}
    for clip in plans[args.cohort]:
        name = clip.video.split(":")[1]
        videos[name] = export(reader, clip, args.output / name)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    result = {"cohort": args.cohort, "upstream_manifests": reader.hashes,
              "pixel_reads": reader.counts, "videos": videos}
    args.manifest.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
