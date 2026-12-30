"""Full canonical Section 6 Kernel-UDP re-evaluation for optimized GRACE_WebRTC.

Replays every GRACE_WebRTC block in the paper's exact canonical manifest
(`configs/experiments/sec6_canonical_1704_manifest.json`) plus the previously omitted
interactive/stress suites (Cat. IIb S1-S6, congestion shocks, wireless loss sweep,
live deadline sweep, and clean 8 Mb/s headroom) — 342 Kernel-UDP sessions total —
saving audited results cleanly under `artifacts/grace_v2_eval/` without mutating
legacy archives.

Usage:
  SUMI_NATIVE_PYTHON=<path-to-cuda-venv>/bin/python \
    .venv/bin/python -m benchmarks.run_grace_v2_paper_eval --stages all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import run_level2_kernel_tcp_suite as suite
from benchmarks import run_rtc_phase2_verify as p2v
from benchmarks import run_rtc_v3_overlap_eval as v3ov
from benchmarks import run_sec63_65_eval as s63

MANIFEST_PATH = ROOT / "configs/experiments/sec6_canonical_1704_manifest.json"
OUT_ROOT = ROOT / "artifacts/grace_1080p_eval"

STAGE_TO_SUBDIR = {
    "real_main24": "main24",
    "real_holdout24": "holdout24",
    "real_blind24": "blind24",
    "showcase_v2": "showcase_v2",
    "cliffs": "cliffs",
    "loss": "loss",
    "deadline": "deadline",
    "headroom_8mbps": "headroom_8mbps",
}
ALL_STAGES = tuple(STAGE_TO_SUBDIR.keys())


def build_grace_jobs(
    stages: list[str],
    *,
    out_root: Path | None = None,
    gop_frames: int = 129,
) -> list[tuple[str, Path, dict[str, Any]]]:
    entries = json.loads(MANIFEST_PATH.read_bytes())
    base_out = out_root if out_root is not None else OUT_ROOT
    out: list[tuple[str, Path, dict[str, Any]]] = []
    for st in stages:
        sub = STAGE_TO_SUBDIR[st]
        # For real_* stages, take canonical GRACE_WebRTC entries directly; for S1-S6 / sec63-65,
        # clone the exact matched Sumi block parameters with GRACE_WebRTC method/codec_key.
        src_method = "GRACE_WebRTC" if st.startswith("real_") else "Sumi"
        st_entries = [e for e in entries if e["stage"] == st and e["job"]["method"] == src_method]
        for e in st_entries:
            j = dict(e["job"])
            j["method"] = "GRACE_WebRTC"
            j["runner"] = "neural"
            j["codec_key"] = "grace_webrtc"
            j["gop_frames"] = int(gop_frames)
            j["video_path"] = str(ROOT / j["video_path"])
            if j.get("trace_path"):
                j["trace_path"] = str(ROOT / j["trace_path"])
            folder = base_out / sub / j["group"] / "GRACE_WebRTC"
            out.append((st, folder, j))
    return out


def _clean_partial(folder: Path) -> None:
    for rel in ("summary.json", "sender", "receiver", "net_ledger.json", "ready.json"):
        p = folder / rel
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stages", nargs="+", default=["all"], choices=[*ALL_STAGES, "all"])
    ap.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    ap.add_argument("--gop-frames", type=int, default=129)
    ap.add_argument("--variant", type=str, default="lite", choices=["lite", "full"])
    ap.add_argument("--adaptive-res", type=int, default=0, choices=[0, 1])
    ap.add_argument("--grace-max-clean-enc-ms", type=float, default=35.0)
    ap.add_argument("--tx-gpu", type=str, default="0")
    ap.add_argument("--rx-gpu", type=str, default="0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root

    os.environ["SUMI_TX_GPU"] = str(args.tx_gpu)
    os.environ["SUMI_RX_GPU"] = str(args.rx_gpu)
    os.environ.setdefault("SUMI_GRACE_COMPILE", "1")
    os.environ.setdefault("SUMI_GRACE_FAST_CUDNN", "1")
    os.environ["SUMI_GRACE_VARIANT"] = str(args.variant)
    os.environ["SUMI_GRACE_ADAPTIVE_RES"] = str(args.adaptive_res)

    stages = list(ALL_STAGES) if "all" in args.stages else list(args.stages)
    selected = build_grace_jobs(stages, out_root=out_root, gop_frames=args.gop_frames)

    # Validate all paths exist before launching
    for _st, _folder, j in selected:
        assert Path(j["video_path"]).is_dir(), f"Missing video: {j['video_path']}"
        if j.get("trace_path"):
            assert Path(j["trace_path"]).is_file(), f"Missing trace: {j['trace_path']}"

    per_stage_total: Counter[str] = Counter()
    per_stage_done: Counter[str] = Counter()
    todo: list[tuple[str, Path, dict[str, Any]]] = []
    for st, folder, job in selected:
        per_stage_total[st] += 1
        if s63.check_valid(folder, job):
            per_stage_done[st] += 1
        else:
            todo.append((st, folder, job))

    print(
        f"[grace_eval] out={out_root} variant={args.variant} gop={args.gop_frames} TX_GPU={args.tx_gpu} RX_GPU={args.rx_gpu} "
        f"ADAPTIVE_RES={os.environ['SUMI_GRACE_ADAPTIVE_RES']} "
        f"max_enc_ms={args.grace_max_clean_enc_ms}",
        flush=True,
    )
    for st in stages:
        tot = per_stage_total[st]
        dn = per_stage_done[st]
        print(f"  stage={st:16s} total={tot:3d} done={dn:3d} todo={tot - dn:3d}", flush=True)
    print(f"TOTAL SELECTED={len(selected)} DONE={len(selected) - len(todo)} TODO={len(todo)}", flush=True)

    if args.dry_run or not todo:
        return 0

    if find_spec("cv2") is not None:
        raise RuntimeError(
            "Run orchestrator with .venv/bin/python (PyAV scoring) and SUMI_NATIVE_PYTHON for workers."
        )

    # Deterministic shuffled order across stages to avoid any systematic thermal/temporal drift
    rng = random.Random(20261230)
    rng.shuffle(todo)

    folder_map: dict[int, Path] = {}
    todo_jobs: list[dict[str, Any]] = []
    for _st, folder, job in todo:
        folder.mkdir(parents=True, exist_ok=True)
        _clean_partial(folder)
        (folder / "job.json").write_text(json.dumps(job, indent=2) + "\n")
        folder_map[id(job)] = folder
        todo_jobs.append(job)

    paths = {j["video"]: Path(j["video_path"]) for j in todo_jobs}
    videos = {vname: suite.read_prepared(path) for vname, path in paths.items()}
    cal_manifest = json.loads(p2v.FROZEN_CAL_MANIFEST.read_bytes())

    v3ov.execute_todo_jobs(
        todo_jobs,
        folder_fn=lambda j: folder_map[id(j)],
        videos=videos,
        cal_manifest=cal_manifest,
        max_clean_enc_ms=30.0,
        grace_max_clean_enc_ms=args.grace_max_clean_enc_ms,
        prefix="grace-v3-paper-",
        cpu_workers=1,
    )

    ok = bad = 0
    for _st, folder, job in todo:
        if s63.check_valid(folder, job):
            ok += 1
        else:
            bad += 1
            print(f"  [WARN] invalid session after run: {folder}", flush=True)
    print(f"[grace_eval] COMPLETE ok={ok} bad={bad}", flush=True)
    if bad > 0:
        raise RuntimeError(f"Found {bad} invalid GRACE_WebRTC sessions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
