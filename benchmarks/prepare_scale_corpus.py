"""Build the strictly disjoint CPAT-Scale HD/1080p training corpus on NVMe."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]

UVG_FORBIDDEN = {
    "beauty",
    "bosphorus",
    "honeybee",
    "jockey",
    "readysteadygo",
    "readysetgo",
    "shakendry",
    "yachtride",
}

XIPH_1080P_FILES = [
    "aspen_1080p.y4m",
    "blue_sky_1080p25.y4m",
    "controlled_burn_1080p.y4m",
    "crowd_run_1080p50.y4m",
    "dinner_1080p30.y4m",
    "ducks_take_off_1080p50.y4m",
    "factory_1080p30.y4m",
    "in_to_tree_1080p50.y4m",
    "life_1080p30.y4m",
    "old_town_cross_1080p50.y4m",
    "park_joy_1080p50.y4m",
    "pedestrian_area_1080p25.y4m",
    "red_kayak_1080p.y4m",
    "riverbed_1080p25.y4m",
    "rush_field_cuts_1080p.y4m",
    "rush_hour_1080p25.y4m",
    "sintel_trailer_2k_1080p24.y4m",
    "snow_mnt_1080p.y4m",
    "speed_bag_1080p.y4m",
    "station2_1080p25.y4m",
    "sunflower_1080p25.y4m",
    "touchdown_pass_1080p.y4m",
    "tractor_1080p25.y4m",
    "west_wind_easy_1080p.y4m",
]


def _contiguous_runs(frame_hashes: list[dict], min_len: int = 8) -> list[tuple[int, int]]:
    stems = [int(Path(item["file"]).stem) for item in frame_hashes]
    runs: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, len(stems) + 1):
        if idx == len(stems) or stems[idx] != stems[idx - 1] + 1:
            length = idx - start
            if length >= min_len:
                runs.append((start, length))
            start = idx
    return runs


def _forbidden_ids(cpat_root: Path) -> tuple[set[str], dict[str, list[str]]]:
    holdout_path = ROOT / "third_party/CP-AdapTok-pht-tok/configs/sequence_manifest.json"
    seq_manifest = json.loads(holdout_path.read_text())
    holdout = sorted({row["video"] for row in seq_manifest["training"]["holdout"]})

    val_recs = json.loads((cpat_root / "data/manifests/cpat_validation.json").read_text())["records"]
    test_recs = json.loads((cpat_root / "data/manifests/cpat_test.json").read_text())["records"]
    val_ids = sorted({r["content_id"] for r in val_recs})
    test_ids = sorted({r["content_id"] for r in test_recs})

    forbidden: set[str] = set(UVG_FORBIDDEN)
    for cid in [*holdout, *val_ids, *test_ids]:
        forbidden.add(cid.lower())
        forbidden.add(cid.split(":", 1)[-1].lower())
    return forbidden, {"holdout": holdout, "validation": val_ids, "test": test_ids, "uvg": sorted(UVG_FORBIDDEN)}


def _is_forbidden(content_id: str, forbidden: set[str]) -> bool:
    low = content_id.lower()
    short = low.split(":", 1)[-1]
    return low in forbidden or short in forbidden


def _prepare_cpat_train(cpat_root: Path, out_frames_dir: Path, forbidden: set[str]) -> list[dict]:
    records = json.loads((cpat_root / "data/manifests/cpat_train.json").read_text())["records"]
    entries: list[dict] = []
    for rec in sorted(records, key=lambda r: r["content_id"]):
        cid = rec["content_id"]
        if rec.get("role") != "train" or rec.get("resized") or _is_forbidden(cid, forbidden):
            continue
        w, h = rec["resolution"]
        if w < 1280 or h < 720 or len(rec["frame_hashes"]) < 8:
            continue
        seq_dir = Path(rec["path"])
        if not seq_dir.is_dir():
            continue
        for r_start, r_len in _contiguous_runs(rec["frame_hashes"], min_len=8):
            slice_hashes = rec["frame_hashes"][r_start : r_start + r_len]
            src_paths = [seq_dir / item["file"] for item in slice_hashes]
            if w > 1920 and h > 1080:
                safe = cid.replace(":", "_").replace("/", "_")
                dest_dir = out_frames_dir / f"cpat1080p_{safe}_r{r_start:04d}"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dst_paths = [dest_dir / f"{i:04d}.jpg" for i in range(r_len)]
                if not all(p.is_file() for p in dst_paths):
                    for sp, dp in zip(src_paths, dst_paths, strict=True):
                        img = cv2.imread(str(sp), cv2.IMREAD_COLOR)
                        if img is None:
                            raise RuntimeError(f"Failed to read {sp}")
                        ds = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(dp), ds, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
                eff_w, eff_h = 1920, 1080
                frame_paths = [str(p) for p in dst_paths]
            else:
                eff_w, eff_h = int(w), int(h)
                frame_paths = [str(p) for p in src_paths]
            entries.append({
                "run_id": f"cpat:{cid}:r{r_start}",
                "content_id": cid,
                "source": "cpat_train",
                "width": eff_w,
                "height": eff_h,
                "num_frames": r_len,
                "frame_paths": frame_paths,
            })
    return entries


def _download_xiph_one(fname: str, out_frames_dir: Path, forbidden: set[str], max_frames: int) -> dict | None:
    stem = fname.removesuffix(".y4m")
    if _is_forbidden(stem, forbidden):
        raise RuntimeError(f"Forbidden UVG overlap: {stem}")
    dest_dir = out_frames_dir / f"xiph_{stem}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("*.jpg"))
    if len(existing) >= 48:
        img = cv2.imread(str(existing[0]))
        if img is not None and img.shape[:2] == (1080, 1920):
            return {
                "run_id": f"xiph:{stem}",
                "content_id": f"Xiph:{stem}",
                "source": "xiph_derf_1080p",
                "width": 1920,
                "height": 1080,
                "num_frames": len(existing),
                "frame_paths": [str(p) for p in existing],
            }

    for p in existing:
        p.unlink(missing_ok=True)
    # Allocate enough bytes for header + min(72, max_frames) of YUV420p 1080p (~3.11 MB/frame)
    target_frames = min(72, max_frames)
    byte_limit = 4096 + target_frames * (1920 * 1080 * 3 // 2 + 32)
    url = f"https://media.xiph.org/video/derf/y4m/{fname}"
    with tempfile.NamedTemporaryFile(suffix=".y4m", delete=True) as tmp:
        res = subprocess.run(
            ["curl", "-fsSL", "--retry", "1", "--max-time", "180",
             "--range", f"0-{byte_limit - 1}", url, "-o", tmp.name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if Path(tmp.name).stat().st_size < 150_000_000:
            if res.returncode != 0:
                return None
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "yuv4mpegpipe", "-i", tmp.name,
             "-frames:v", str(target_frames), "-qscale:v", "2", str(dest_dir / "%04d.jpg")],
            check=False,
        )
    frames = sorted(dest_dir.glob("*.jpg"))
    if len(frames) < 48:
        return None
    img = cv2.imread(str(frames[0]))
    if img is None or img.shape[:2] != (1080, 1920):
        return None
    return {
        "run_id": f"xiph:{stem}",
        "content_id": f"Xiph:{stem}",
        "source": "xiph_derf_1080p",
        "width": 1920,
        "height": 1080,
        "num_frames": len(frames),
        "frame_paths": [str(p) for p in frames],
    }


def _download_inter4k_one(idx: int, out_frames_dir: Path, max_frames: int) -> dict | None:
    dest_dir = out_frames_dir / f"inter4k_{idx:04d}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("*.jpg"))
    if len(existing) >= 48:
        img = cv2.imread(str(existing[0]))
        if img is not None and img.shape[:2] == (1080, 1920):
            return {
                "run_id": f"inter4k:{idx:04d}",
                "content_id": f"Inter4K:{idx:04d}",
                "source": "inter4k_1080p",
                "width": 1920,
                "height": 1080,
                "num_frames": len(existing),
                "frame_paths": [str(p) for p in existing],
            }

    for p in existing:
        p.unlink(missing_ok=True)
    urls = [
        f"https://huggingface.co/datasets/Shilin-LU/Inter4k/resolve/main/Inter4K/60fps/UHD/{idx}.mp4",
        f"https://hf-mirror.com/datasets/Shilin-LU/Inter4k/resolve/main/Inter4K/60fps/UHD/{idx}.mp4",
    ]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        downloaded = False
        for url in urls:
            res = subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "--max-time", "120", url, "-o", tmp.name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0 and Path(tmp.name).stat().st_size > 100_000:
                downloaded = True
                break
        if not downloaded:
            return None
        conv = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-threads", "2", "-i", tmp.name,
             "-vf", "scale=1920:1080:flags=area", "-frames:v", str(max_frames),
             "-qscale:v", "2", str(dest_dir / "%04d.jpg")],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if conv.returncode != 0:
            return None

    frames = sorted(dest_dir.glob("*.jpg"))
    if len(frames) < 48:
        for p in frames:
            p.unlink(missing_ok=True)
        return None
    img = cv2.imread(str(frames[0]))
    if img is None or img.shape[:2] != (1080, 1920):
        for p in frames:
            p.unlink(missing_ok=True)
        return None
    return {
        "run_id": f"inter4k:{idx:04d}",
        "content_id": f"Inter4K:{idx:04d}",
        "source": "inter4k_1080p",
        "width": 1920,
        "height": 1080,
        "num_frames": len(frames),
        "frame_paths": [str(p) for p in frames],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpat-root",
        type=Path,
        default=Path(os.environ.get("CPAT_ROOT", str(Path.home() / "CP-AdapTok"))),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/scale_data")
    parser.add_argument("--inter4k-start", type=int, default=1)
    parser.add_argument("--inter4k-end", type=int, default=370)
    parser.add_argument("--max-frames-per-clip", type=int, default=96)
    parser.add_argument("--xiph-workers", type=int, default=12)
    parser.add_argument("--inter4k-workers", type=int, default=20)
    args = parser.parse_args()

    out_frames = args.output / "frames"
    out_frames.mkdir(parents=True, exist_ok=True)
    forbidden, split_audit = _forbidden_ids(args.cpat_root)

    print("Preparing strict non-holdout CPAT Train sequences...", flush=True)
    cpat_entries = _prepare_cpat_train(args.cpat_root, out_frames, forbidden)
    print(f"  CPAT Train: {len(cpat_entries)} runs, {sum(e['num_frames'] for e in cpat_entries)} frames", flush=True)

    print(f"Downloading & extracting {len(XIPH_1080P_FILES)} Xiph 1080p sequences...", flush=True)
    xiph_entries: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.xiph_workers) as pool:
        futs = {
            pool.submit(_download_xiph_one, fn, out_frames, forbidden, args.max_frames_per_clip): fn
            for fn in XIPH_1080P_FILES
        }
        for fut in concurrent.futures.as_completed(futs):
            fn = futs[fut]
            try:
                entry = fut.result()
                if entry is not None:
                    xiph_entries.append(entry)
                else:
                    print(f"  [WARN] Xiph incomplete: {fn}", flush=True)
            except Exception as err:
                print(f"  [WARN] Xiph failed {fn}: {err}", flush=True)
    xiph_entries.sort(key=lambda e: e["run_id"])
    print(f"  Xiph 1080p: {len(xiph_entries)} runs, {sum(e['num_frames'] for e in xiph_entries)} frames", flush=True)

    inter4k_ids = list(range(args.inter4k_start, args.inter4k_end + 1))
    print(f"Downloading & extracting Inter4K UHD->1080p clips ({inter4k_ids[0]}..{inter4k_ids[-1]})...", flush=True)
    inter4k_entries: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.inter4k_workers) as pool:
        futs = {
            pool.submit(_download_inter4k_one, idx, out_frames, args.max_frames_per_clip): idx
            for idx in inter4k_ids
        }
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            entry = fut.result()
            if entry is not None:
                inter4k_entries.append(entry)
            if done % 50 == 0 or done == len(inter4k_ids):
                print(
                    f"  Inter4K progress: {done}/{len(inter4k_ids)} completed ({len(inter4k_entries)} valid)",
                    flush=True,
                )
    inter4k_entries.sort(key=lambda e: e["run_id"])

    all_entries = [*cpat_entries, *xiph_entries, *inter4k_entries]
    overlap = [e["content_id"] for e in all_entries if _is_forbidden(e["content_id"], forbidden)]
    if overlap:
        raise RuntimeError(f"Disjointness check failed: {overlap}")

    by_source: dict[str, dict[str, int]] = {}
    for e in all_entries:
        src = by_source.setdefault(e["source"], {"runs": 0, "frames": 0, "frames_1080p": 0})
        src["runs"] += 1
        src["frames"] += e["num_frames"]
        if e["width"] == 1920 and e["height"] == 1080:
            src["frames_1080p"] += e["num_frames"]

    manifest = {
        "schema_version": 1,
        "corpus": "CPAT-Scale",
        "total_runs": len(all_entries),
        "total_frames": sum(e["num_frames"] for e in all_entries),
        "native_1080p_runs": sum(1 for e in all_entries if e["width"] == 1920 and e["height"] == 1080),
        "native_1080p_frames": sum(e["num_frames"] for e in all_entries if e["width"] == 1920 and e["height"] == 1080),
        "by_source": by_source,
        "disjoint_verification": {
            "overlap_count": len(overlap),
            "excluded_splits": split_audit,
        },
        "runs": all_entries,
    }
    manifest_path = args.output / "scale_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Saved {manifest_path}: {manifest['total_runs']} runs, {manifest['total_frames']} frames "
        f"({manifest['native_1080p_runs']} runs / {manifest['native_1080p_frames']} frames at 1920x1080).",
        flush=True,
    )


if __name__ == "__main__":
    main()
