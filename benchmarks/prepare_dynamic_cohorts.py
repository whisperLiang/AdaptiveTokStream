"""Prepare strictly disjoint 1080p@30fps held-out video cohorts for dynamic streaming evaluation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import prepare_video, read_prepared, write_json

ROOT = Path(__file__).resolve().parents[1]
SCALE_MANIFEST = ROOT / "artifacts/scale_data/scale_manifest.json"
CPAT_TEST_MANIFEST = ROOT / "third_party/CP-AdapTok-pht-tok/data/manifests/cpat_test.json"
DAVIS_VAL_DIR = Path(os.environ.get("ATS_DAVIS_VAL_DIR", Path.home() / "CP-AdapTok/data/large_scale/davis2017/validation"))
OUT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"

UVG_CLIPS = [
    ("Beauty", "portrait_hair_detail"),
    ("Bosphorus", "water_boat_pan"),
    ("HoneyBee", "static_macro_nature"),
    ("Jockey", "fast_pan_horse"),
    ("ReadySteadyGo", "fast_motion_signage"),
    ("ShakeNDry", "complex_splash_texture"),
    ("YachtRide", "water_rigging_detail"),
]
DAVIS_VAL_PREPARED = [
    ("soapbox", ROOT / "artifacts/data/long/soapbox", "crowd_vehicle_motion"),
    ("dance-twirl", ROOT / "artifacts/data/long/dance-twirl", "human_twirl_motion"),
]
DAVIS_VAL_BUILD = [
    ("camel", "outdoor_animal_rock"),
    ("breakdance", "rapid_human_crowd"),
]
CALIBRATION_CLIPS = ["car-turn", "mallard-fly", "surf", "train"]


def _verify_disjoint_from_training(names: list[str]) -> dict[str, Any]:
    scale = json.loads(SCALE_MANIFEST.read_bytes())
    train_ids = {
        str(r.get("content_id", "")).lower().split(":", 1)[-1]
        for r in scale.get("runs", [])
    }
    sealed = json.loads(CPAT_TEST_MANIFEST.read_bytes())
    sealed_ids = {
        str(r.get("content_id", "")).lower().split(":", 1)[-1]
        for r in sealed.get("records", [])
    }
    overlaps = [n for n in names if n.lower() in train_ids or n.lower() in sealed_ids]
    if overlaps:
        raise RuntimeError(f"Disjointness check failed: {overlaps}")
    return {"overlap_with_training": 0, "overlap_with_sealed_test": 0, "checked": names}


def _prepare_davis_seq(name: str, out_dir: Path) -> None:
    if (out_dir / "video.json").is_file() and (out_dir / "frames.rgb").is_file():
        read_prepared(out_dir)
        return
    src_dir = DAVIS_VAL_DIR / name
    imgs = sorted(src_dir.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"Missing DAVIS validation images: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_rgb = out_dir / "frames.tmp.rgb"
    pts_us = [round(i * 1_000_000 / 30) for i in range(len(imgs))]
    with tmp_rgb.open("wb") as handle:
        for img_path in imgs:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to read {img_path}")
            if bgr.shape[1] != 1920 or bgr.shape[0] != 1080:
                raise ValueError(f"Expected 1920x1080 for {img_path}, got {bgr.shape[1]}x{bgr.shape[0]}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            handle.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    meta = {
        "source": str(src_dir.resolve()),
        "input_sha256": sha256(imgs[0]),
        "start": 0,
        "width": 1920,
        "height": 1080,
        "fps": "30",
        "length": len(imgs),
        "source_pts_us": pts_us,
        "pts_us": pts_us,
        "frames_sha256": sha256(tmp_rgb),
        "storage": "frames.rgb",
        "split": "validation",
        "video": f"DAVIS2017:{name}",
    }
    tmp_rgb.replace(out_dir / "frames.rgb")
    write_json(out_dir / "video.json", meta)
    read_prepared(out_dir)


def _prepare_mae_lecture(out_dir: Path) -> None:
    if (out_dir / "video.json").is_file() and (out_dir / "frames.rgb").is_file():
        v = read_prepared(out_dir)
        if v.width == 1920 and v.height == 1080 and len(v.pts_us) == 300:
            return
    src_mp4 = ROOT / "artifacts/dynamic_streaming_eval/sources/Lecture.mp4"
    if not src_mp4.is_file():
        src_mp4.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ats_mae_src_") as tmp:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                 "https://github.com/hkust-spark/MAE-NSDI-26.git", tmp],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["git", "-C", tmp, "sparse-checkout", "set", "my_experiment/data"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            shutil.copy2(Path(tmp) / "my_experiment/data/Lecture.mp4", src_mp4)
    prepare_video(src_mp4, out_dir, limit_frames=300, fps_override="30")
    v = read_prepared(out_dir)
    if v.width != 1920 or v.height != 1080 or len(v.pts_us) != 300:
        raise ValueError(f"Unexpected MAE Lecture geometry: {v.width}x{v.height} len={len(v.pts_us)}")


def _prepare_concat_uvg(name: str, clip_names: list[str], out_dir: Path) -> None:
    expected_len = len(clip_names) * 300
    if (out_dir / "video.json").is_file() and (out_dir / "frames.rgb").is_file():
        v = read_prepared(out_dir)
        if len(v.pts_us) == expected_len and v.width == 1920 and v.height == 1080:
            return
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_rgb = out_dir / "frames.tmp.rgb"
    pts_us = [round(i * 1_000_000 / 30) for i in range(expected_len)]
    with tmp_rgb.open("wb") as out_f:
        for cname in clip_names:
            v = read_prepared(ROOT / "artifacts/data/uvg" / cname)
            for idx in range(0, len(v.pts_us), 30):
                out_f.write(np.ascontiguousarray(v.frames[idx : idx + 30]).tobytes())
    meta = {
        "source": ",".join(clip_names),
        "input_sha256": sha256(ROOT / "artifacts/data/uvg" / clip_names[0] / "video.json"),
        "start": 0,
        "width": 1920,
        "height": 1080,
        "fps": "30",
        "length": expected_len,
        "source_pts_us": pts_us,
        "pts_us": pts_us,
        "frames_sha256": sha256(tmp_rgb),
        "storage": "frames.rgb",
        "split": "validation_concat",
        "video": name,
    }
    tmp_rgb.replace(out_dir / "frames.rgb")
    write_json(out_dir / "video.json", meta)
    read_prepared(out_dir)


def _clip_entry(name: str, path: Path, source: str, category: str) -> dict[str, Any]:
    v = read_prepared(path)
    meta = json.loads((path / "video.json").read_bytes())
    return {
        "name": name,
        "path": str(path.resolve()),
        "source": source,
        "category": category,
        "width": v.width,
        "height": v.height,
        "fps": float(v.fps),
        "frames": len(v.pts_us),
        "duration_s": round(len(v.pts_us) / float(v.fps), 3),
        "frames_sha256": meta["frames_sha256"],
    }


def main() -> int:
    heldout_root = ROOT / "artifacts/data/test_heldout"
    for name, _ in DAVIS_VAL_BUILD:
        _prepare_davis_seq(name, heldout_root / name)
    _prepare_mae_lecture(heldout_root / "mae_lecture")

    uvg_cycle = ["Beauty", "Bosphorus", "Jockey", "ReadySteadyGo", "ShakeNDry", "YachtRide"]
    long_root = ROOT / "artifacts/data/long_session"
    _prepare_concat_uvg("uvg_concat_60s", uvg_cycle, long_root / "uvg_concat_60s")
    _prepare_concat_uvg("uvg_concat_120s", uvg_cycle * 2, long_root / "uvg_concat_120s")

    streaming_test: list[dict[str, Any]] = []
    for name, cat in UVG_CLIPS:
        streaming_test.append(_clip_entry(name, ROOT / "artifacts/data/uvg" / name, "UVG", cat))
    streaming_test.append(_clip_entry("mae_lecture", heldout_root / "mae_lecture", "MAE-NSDI-26", "lecture_screen_text"))
    for name, path, cat in DAVIS_VAL_PREPARED:
        streaming_test.append(_clip_entry(name, path, "DAVIS2017-val", cat))
    for name, cat in DAVIS_VAL_BUILD:
        streaming_test.append(_clip_entry(name, heldout_root / name, "DAVIS2017-val", cat))

    calibration = [
        _clip_entry(name, ROOT / "artifacts/data/calibration" / name, "DAVIS2017-train-cal", "calibration")
        for name in CALIBRATION_CLIPS
    ]
    long_sessions = [
        _clip_entry("uvg_concat_60s", long_root / "uvg_concat_60s", "UVG-Concat", "multi_scene_60s"),
        _clip_entry("uvg_concat_120s", long_root / "uvg_concat_120s", "UVG-Concat", "multi_scene_120s"),
    ]
    disjoint = _verify_disjoint_from_training([c["name"] for c in streaming_test])

    payload = {
        "schema_version": 1,
        "resolution": [1920, 1080],
        "fps": 30,
        "disjoint_verification": disjoint,
        "calibration": calibration,
        "streaming_test": streaming_test,
        "pareto_subset_6": [
            c for c in streaming_test
            if c["name"] in ("Beauty", "HoneyBee", "ReadySteadyGo", "ShakeNDry", "mae_lecture", "soapbox")
        ],
        "long_sessions": long_sessions,
    }
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT_MANIFEST, payload)
    print(f"Prepared {len(streaming_test)} streaming_test clips, {len(calibration)} calibration clips, {len(long_sessions)} long sessions.")
    print("Disjoint check:", disjoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
