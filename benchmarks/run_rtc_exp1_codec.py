"""Exp 1: Progressive Codec RD, Prefix Curve, BD-Rate, Throughput & VRAM Microbenchmark."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from benchmarks.eval_scale_models import bjontegaard_delta
from benchmarks.run_e1_codec_bench import _slice_video, _to_u8_tchw, _vmaf_parallel_batch

ROOT = Path(__file__).resolve().parents[1]
PY_NATIVE = os.environ.get("ATS_NATIVE_PYTHON", sys.executable)
EXT_DUAL = os.environ.get("ATS_EXTENSION_DIR", str(Path.home() / "CP-AdapTok/.build/pht-tok/dual/site"))
PHT_V2_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v2_joint"
PHT_V3_WEIGHTS = ROOT / "artifacts/weights/pht_tok_ld_v3_dual"
NATIVE_WEIGHTS = Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", Path.home() / "CP-AdapTok/checkpoints"))
COHORT_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/video_cohorts.json"
OLD_E1_CSV = ROOT / "artifacts/dynamic_streaming_eval/e1_codec/e1_all_rd.csv"
OLD_TP_JSON = ROOT / "artifacts/dynamic_streaming_eval/e1_codec/throughput_and_incremental.json"
OLD_SF_TP_JSON = ROOT / "artifacts/dynamic_streaming_eval/e1_codec/throughput_sf.json"

EXP1_VIDEOS = (
    "Beauty",
    "Bosphorus",
    "HoneyBee",
    "Jockey",
    "ReadySteadyGo",
    "ShakeNDry",
    "YachtRide",
    "mae_lecture",
)

CODEC_TAGS = {
    "native_ld": {
        "backend": "native_ld",
        "variant": "drec",
        "layers": None,
        "reference_stage": None,
        "checkpoint": NATIVE_WEIGHTS,
    },
    "pht_ld_v2_kref1_l8": {
        "backend": "pht_ld",
        "variant": "drec",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_V2_WEIGHTS,
    },
    "pht_ld_v2_kref5_l8": {
        "backend": "pht_ld",
        "variant": "drec",
        "layers": 8,
        "reference_stage": 5,
        "checkpoint": PHT_V2_WEIGHTS,
    },
    "pht_ld_v3_kref1_l8": {
        "backend": "pht_ld",
        "variant": "drec",
        "layers": 8,
        "reference_stage": 1,
        "checkpoint": PHT_V3_WEIGHTS,
    },
    "pht_ld_v3_kref5_l8": {
        "backend": "pht_ld",
        "variant": "drec",
        "layers": 8,
        "reference_stage": 5,
        "checkpoint": PHT_V3_WEIGHTS,
    },
}


def _exp1_tags(suite_name: str) -> tuple[str, str, str]:
    if suite_name == "v3":
        return ("native_ld", "pht_ld_v3_kref1_l8", "pht_ld_v3_kref5_l8")
    return ("native_ld", "pht_ld_v2_kref1_l8", "pht_ld_v2_kref5_l8")


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = EXT_DUAL
    env["PYTHONPATH"] = f"{EXT_DUAL}:{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"
    return env


def run_worker(tag: str, out_json: Path, *, max_frames: int = 80, device: str = "cuda:0") -> None:
    import torch

    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.backends.registry import BackendConfig, build_backend
    from adaptivetokstream.cli import _seed
    from adaptivetokstream.media import read_prepared, write_json
    from adaptivetokstream.metrics import QualityMetrics, aggregate_quality

    _seed(272026)
    spec = CODEC_TAGS[tag]
    cfg = BackendConfig(
        spec["backend"],
        variant=spec["variant"],
        layers=spec["layers"],
        reference_stage=spec["reference_stage"],
        checkpoint=Path(spec["checkpoint"]),
        device=device,
    )
    backend = build_backend(cfg)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    vid_map = {r["name"]: r for r in cohorts if r["name"] in EXP1_VIDEOS}

    qm = QualityMetrics(device, perceptual=True, batch_size=8, include_dists=True)
    enc = backend.create_encoder()
    dec = backend.create_decoder(isolated=backend.capabilities.isolate_native_peers)
    rows: list[dict[str, Any]] = []
    stage_cnt = int(backend.capabilities.layers)
    incremental = bool(backend.capabilities.incremental_entropy_decode)

    try:
        # Warmup on first clip first 4 frames before timing/eval
        warm_vid = _slice_video(read_prepared(Path(vid_map["ReadySteadyGo"]["path"])), 6)
        enc.reset()
        dec.reset()
        for fi in range(len(warm_vid.pts_us)):
            u_w = enc.encode(
                FrameBatch(warm_vid.frames[fi : fi + 1], (fi,), (int(warm_vid.pts_us[fi]),)),
                qp=48, force_intra=(fi == 0),
            )
            dec.decode_fragment(u_w.descriptor, 0, u_w.prefix(u_w.descriptor.full_stage), u_w.descriptor.full_stage, render=True)
            dec.retire(u_w.descriptor.unit_id)

        for vname in EXP1_VIDEOS:
            vent = vid_map[vname]
            print(f"[Exp1] {tag} / {vname} ...", flush=True)
            video = _slice_video(read_prepared(Path(vent["path"])), max_frames)
            fps = float(video.fps)
            nframes = len(video.pts_us)
            dur_s = nframes / fps
            arr_ref = np.asarray(video.frames[:nframes])

            for qp in (16, 32, 48, 63):
                enc.reset()
                dec.reset()
                stage_recs = [np.empty_like(arr_ref) for _ in range(stage_cnt)]
                stage_bytes = [0 for _ in range(stage_cnt)]
                all_decode_ok = [True for _ in range(stage_cnt)]
                for fi in range(nframes):
                    batch = FrameBatch(arr_ref[fi : fi + 1], (fi,), (int(video.pts_us[fi]),))
                    u = enc.encode(batch, qp=qp, force_intra=(fi == 0))
                    d = u.descriptor
                    if d.is_intra:
                        res = dec.decode_fragment(d, 0, u.payload, 1, render=True)
                        if res.frames is None:
                            all_decode_ok[0] = False
                        else:
                            fu8 = _to_u8_tchw(res.frames)[0]
                            for stg in range(1, stage_cnt + 1):
                                stage_recs[stg - 1][fi] = fu8
                                stage_bytes[stg - 1] += len(u.payload)
                    elif incremental:
                        prev_off = 0
                        for stg in range(1, d.full_stage + 1):
                            end_off = d.end_offset(stg)
                            res = dec.decode_fragment(d, prev_off, u.payload[prev_off:end_off], stg, render=True)
                            if res.frames is None:
                                all_decode_ok[stg - 1] = False
                            else:
                                stage_recs[stg - 1][fi] = _to_u8_tchw(res.frames)[0]
                            stage_bytes[stg - 1] += end_off
                            prev_off = end_off
                        for stg in range(d.full_stage + 1, stage_cnt + 1):
                            stage_recs[stg - 1][fi] = stage_recs[d.full_stage - 1][fi]
                            stage_bytes[stg - 1] += d.end_offset(d.full_stage)
                    else:
                        s_full = d.full_stage
                        res = dec.decode_fragment(d, 0, u.prefix(s_full), s_full, render=True)
                        if res.frames is None:
                            all_decode_ok[s_full - 1] = False
                        else:
                            stage_recs[s_full - 1][fi] = _to_u8_tchw(res.frames)[0]
                        stage_bytes[s_full - 1] += len(u.payload)
                    dec.retire(d.unit_id)

                eval_stages = list(range(1, stage_cnt + 1)) if stage_cnt > 1 else [1]
                recs = [stage_recs[s - 1] for s in eval_stages]
                per_stage_q = [aggregate_quality(items) for items in qm.compare_prefixes(arr_ref, recs)]
                vmafs = _vmaf_parallel_batch(f"exp1_{vname}", arr_ref, recs)
                for idx, stg in enumerate(eval_stages):
                    q = per_stage_q[idx]
                    tot_b = int(stage_bytes[stg - 1])
                    rows.append({
                        "tag": tag,
                        "backend": spec["backend"],
                        "variant": spec["variant"],
                        "layers": stage_cnt,
                        "reference_stage": spec["reference_stage"] if spec["reference_stage"] is not None else 1,
                        "video": vname,
                        "source": vent["source"],
                        "qp": int(qp),
                        "stage": int(stg),
                        "is_full": stg == stage_cnt,
                        "frames": nframes,
                        "mbps": round(tot_b * 8.0 / (dur_s * 1e6), 6),
                        "total_bytes": tot_b,
                        "bytes_per_frame": round(tot_b / nframes, 2),
                        "vmaf": round(float(vmafs[idx]), 4),
                        "mean_frame_psnr": round(float(q["mean_frame_psnr"]), 4),
                        "pooled_psnr": round(float(q["pooled_psnr"]), 4),
                        "ms_ssim": round(float(q["ms_ssim"]), 6) if "ms_ssim" in q else None,
                        "lpips": round(float(q["lpips"]), 5) if "lpips" in q else None,
                        "dists": round(float(q["dists"]), 5) if "dists" in q else None,
                        "prefix_decode_ok": bool(all_decode_ok[stg - 1]),
                    })

        # Timing & peak VRAM on ReadySteadyGo n=80 qp=48 (steady P-frames after unit 0)
        bench_v = _slice_video(read_prepared(Path(vid_map["ReadySteadyGo"]["path"])), max_frames)
        arr_b = np.asarray(bench_v.frames[: len(bench_v.pts_us)])
        enc.reset()
        dec.reset()
        # 5-frame warmup at qp=48 before resetting peak memory stats
        for fi in range(5):
            uw = enc.encode(FrameBatch(arr_b[fi : fi + 1], (fi,), (int(bench_v.pts_us[fi]),)), qp=48, force_intra=(fi == 0))
            dec.decode_fragment(uw.descriptor, 0, uw.prefix(uw.descriptor.full_stage), uw.descriptor.full_stage, render=True)
            dec.retire(uw.descriptor.unit_id)
        enc.reset()
        dec.reset()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        enc_ms_list: list[float] = []
        dec_full_ms_list: list[float] = []
        dec_s1_ms_list: list[float] = []
        encoded_units = []
        for fi in range(len(bench_v.pts_us)):
            batch = FrameBatch(arr_b[fi : fi + 1], (fi,), (int(bench_v.pts_us[fi]),))
            t0 = time.perf_counter()
            u = enc.encode(batch, qp=48, force_intra=(fi == 0))
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            encoded_units.append(u)
            if fi >= 1:
                enc_ms_list.append(dt)

        dec.reset()
        for fi, u in enumerate(encoded_units):
            d = u.descriptor
            t0 = time.perf_counter()
            if incremental and not d.is_intra:
                # Realistic single-pass full decode (commit reference + render final stage)
                ref_s = d.reference_stage
                dec.decode_fragment(d, 0, u.prefix(ref_s), ref_s, render=False)
                if ref_s < d.full_stage:
                    dec.decode_fragment(d, d.end_offset(ref_s), u.delta(ref_s, d.full_stage), d.full_stage, render=True)
            else:
                dec.decode_fragment(d, 0, u.prefix(d.full_stage), d.full_stage, render=True)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            dec.retire(d.unit_id)
            if fi >= 1:
                dec_full_ms_list.append(dt)

        if stage_cnt > 1:
            dec.reset()
            for fi, u in enumerate(encoded_units):
                d = u.descriptor
                min_s = 1 if d.is_intra else max(1, int(d.reference_stage))
                t0 = time.perf_counter()
                dec.decode_fragment(d, 0, u.prefix(min_s), min_s, render=True)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                dec.retire(d.unit_id)
                if fi >= 1:
                    dec_s1_ms_list.append(dt)
        else:
            dec_s1_ms_list = list(dec_full_ms_list)

        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        tp = {
            "tag": tag,
            "enc_fps": round(1000.0 / float(np.mean(enc_ms_list)), 2),
            "dec_full_fps": round(1000.0 / float(np.mean(dec_full_ms_list)), 2),
            "dec_s1_fps": round(1000.0 / float(np.mean(dec_s1_ms_list)), 2),
            "enc_p50_ms": round(float(np.percentile(enc_ms_list, 50)), 2),
            "enc_p95_ms": round(float(np.percentile(enc_ms_list, 95)), 2),
            "dec_full_p50_ms": round(float(np.percentile(dec_full_ms_list, 50)), 2),
            "dec_full_p95_ms": round(float(np.percentile(dec_full_ms_list, 95)), 2),
            "dec_s1_p95_ms": round(float(np.percentile(dec_s1_ms_list, 95)), 2),
            "peak_vram_mb": round(float(peak_vram_mb), 1),
        }
    finally:
        enc.close()
        dec.close()

    write_json(out_json, {"rows": rows, "throughput": tp})


def _plot_exp1(all_rows: list[dict[str, Any]], tp_map: dict[str, Any], out_dir: Path, *, suite_name: str = "v2") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, k1_tag, k5_tag = _exp1_tags(suite_name)
    s_ver = "v3" if suite_name == "v3" else "v2"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel (a): Full RD across codecs (8-video mean where available, else all common videos)
    ax = axes[0]
    curves_a = [
        ("native_ld", "Native DCVC-LD", "#333333", "--", "o"),
        (k1_tag, f"PHT-Tok-LD {s_ver} (k_ref=1, S8)", "#2ca02c", "-", "s"),
        (k5_tag, f"PHT-Tok-LD {s_ver} (k_ref=5, S8)", "#1f77b4", "-", "^"),
        ("native_hts", "Native DCVC-HT-S", "#7f7f7f", ":", "d"),
        ("pht_hts_l8", "PHT-Tok-HT-S (L8)", "#ff7f0e", "-.", "v"),
        ("sf_adaptive", "SF-AdapTok (Full)", "#9467bd", "-.", "P"),
        ("x264_zerolatency", "x264 zerolatency", "#d62728", ":", "x"),
    ]
    for tag, label, col, ls, mk in curves_a:
        full_r = [r for r in all_rows if r["tag"] == tag and str(r.get("is_full")) in ("True", "true", "1") and r["video"] in EXP1_VIDEOS]
        if not full_r:
            continue
        by_qp: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in full_r:
            by_qp[int(r["qp"])].append(r)
        pts = sorted(
            (mean(float(x["mbps"]) for x in grp), mean(float(x["vmaf"]) for x in grp))
            for grp in by_qp.values()
        )
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker=mk, lw=1.6, ms=5, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Bitrate (Mbps)")
    ax.set_ylabel("Mean VMAF (1080p)")
    ax.set_title("(a) Full-Bitstream RD (8 Test Videos)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel (b): Prefix RD Curve (S1..S8 across QP 16/32/48/63 for k_ref=1 vs k_ref=5)
    ax = axes[1]
    for qp, col in ((16, "#1f77b4"), (32, "#ff7f0e"), (48, "#2ca02c"), (63, "#d62728")):
        for tag, ls, mk, suffix in (
            (k1_tag, "-", "o", "k_ref=1"),
            (k5_tag, "--", "^", "k_ref=5"),
        ):
            sub = [r for r in all_rows if r["tag"] == tag and int(r["qp"]) == qp]
            if not sub:
                continue
            by_s: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for r in sub:
                by_s[int(r["stage"])].append(r)
            pts = [(mean(float(x["mbps"]) for x in grp), mean(float(x["vmaf"]) for x in grp)) for _, grp in sorted(by_s.items())]
            lbl = f"QP{qp} ({suffix})" if qp in (32, 48) else (f"QP{qp}" if suffix == "k_ref=1" else None)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker=mk, lw=1.4, ms=4, label=lbl)
    ax.set_xscale("log")
    ax.set_xlabel("Prefix Bitrate (Mbps, Stages 1..8)")
    ax.set_ylabel("Prefix VMAF (Actual Truncated Decode)")
    ax.set_title("(b) 8-Prefix Progressive RD (k_ref=1 vs k_ref=5)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel (c): Enc / Dec Throughput vs 30 FPS Real-Time Threshold
    ax = axes[2]
    tp_tags = [
        ("native_ld", "Native LD"),
        (k1_tag, f"PHT-{s_ver} k1"),
        (k5_tag, f"PHT-{s_ver} k5"),
        ("native_hts", "Native HT-S"),
        ("pht_hts_l8", "PHT HT-S"),
        ("sf_adaptok", "SF-AdapTok"),
    ]
    xs, enc_f, dec_f, xlabels = [], [], [], []
    for t, lab in tp_tags:
        if t in tp_map:
            d = tp_map[t]
            enc_v = float(d.get("enc_fps", d.get("encode_fps", 0)))
            dec_v = float(d.get("dec_full_fps", d.get("decode_fps", 0)))
            xs.append(len(xs))
            enc_f.append(enc_v)
            dec_f.append(dec_v)
            xlabels.append(lab)
    w = 0.36
    x_arr = np.arange(len(xs))
    ax.bar(x_arr - w / 2, enc_f, width=w, label="Encode FPS", color="#1f77b4")
    ax.bar(x_arr + w / 2, dec_f, width=w, label="Decode FPS", color="#2ca02c")
    ax.axhline(30.0, color="crimson", ls="--", lw=1.2, label="30 FPS Target (G2)")
    ax.set_xticks(x_arr)
    ax.set_xticklabels(xlabels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("1080p Throughput (FPS)")
    ax.set_title("(c) GPU Throughput (QP=48, H100)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp1_codec_rd_prefix.png", dpi=160)
    fig.savefig(out_dir / "fig_exp1_codec_rd_prefix.pdf")
    plt.close(fig)


def aggregate_exp1(worker_jsons: dict[str, Path], out_dir: Path, *, suite_name: str = "v2") -> None:
    nat_tag, k1_tag, k5_tag = _exp1_tags(suite_name)
    active_tags = (nat_tag, k1_tag, k5_tag)
    new_rows: list[dict[str, Any]] = []
    tp_map: dict[str, Any] = {}
    for tag, jp in worker_jsons.items():
        obj = json.loads(jp.read_bytes())
        new_rows.extend(obj["rows"])
        tp_map[tag] = obj["throughput"]

    # Merge frozen historical HT-S / SF-AdapTok / AdapTok / x264 / x265 rows from OLD_E1_CSV
    old_rows = list(csv.DictReader(OLD_E1_CSV.open())) if OLD_E1_CSV.is_file() else []
    keep_old = [r for r in old_rows if r["tag"] not in CODEC_TAGS and r["tag"] != "pht_ld_l8"]

    # Normalize column schema across new and historical rows
    cols = [
        "tag", "backend", "variant", "layers", "reference_stage", "video", "source",
        "qp", "stage", "is_full", "frames", "mbps", "total_bytes", "bytes_per_frame",
        "vmaf", "mean_frame_psnr", "pooled_psnr", "ms_ssim", "lpips", "dists", "prefix_decode_ok",
    ]
    merged: list[dict[str, Any]] = []
    for r in new_rows:
        merged.append({c: r.get(c) for c in cols})
    for r in keep_old:
        tot_b = int(r["total_bytes"])
        n_f = int(r["frames"])
        merged.append({
            "tag": r["tag"],
            "backend": r["backend"],
            "variant": r["variant"],
            "layers": r["layers"],
            "reference_stage": 5 if "pht" in r["tag"] else 1,
            "video": r["video"],
            "source": r["source"],
            "qp": int(r["qp"]),
            "stage": int(r["stage"]),
            "is_full": str(r["is_full"]) in ("True", "true", "1"),
            "frames": n_f,
            "mbps": float(r["mbps"]),
            "total_bytes": tot_b,
            "bytes_per_frame": round(tot_b / max(1, n_f), 2),
            "vmaf": float(r["vmaf"]),
            "mean_frame_psnr": float(r["mean_frame_psnr"]),
            "pooled_psnr": float(r["pooled_psnr"]),
            "ms_ssim": float(r["ms_ssim"]) if r.get("ms_ssim") else None,
            "lpips": float(r["lpips"]) if r.get("lpips") else None,
            "dists": float(r["dists"]) if r.get("dists") else None,
            "prefix_decode_ok": True,
        })

    if OLD_TP_JSON.is_file():
        for k, v in json.loads(OLD_TP_JSON.read_bytes()).items():
            if k not in tp_map and k != "native_ld":
                tp_map[k] = v
    if OLD_SF_TP_JSON.is_file():
        for k, v in json.loads(OLD_SF_TP_JSON.read_bytes()).items():
            if k not in tp_map:
                tp_map[k] = v

    with (out_dir / "exp1_rd_all.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in merged:
            w.writerow(r)
    (out_dir / "exp1_throughput_vram.json").write_text(json.dumps(tp_map, indent=2))

    # G4 (100% prefix decode valid), G5 (full bitstream overhead <= 3% vs native_ld), BD-Rate vs native_ld
    all_ok = all(bool(r["prefix_decode_ok"]) for r in new_rows)
    overhead: dict[str, Any] = {}
    for pht_tag in (k1_tag, k5_tag):
        by_qp_pct: dict[str, float] = {}
        for qp in (16, 32, 48, 63):
            nat_b = [float(r["total_bytes"]) for r in new_rows if r["tag"] == nat_tag and int(r["qp"]) == qp]
            pht_b = [float(r["total_bytes"]) for r in new_rows if r["tag"] == pht_tag and int(r["qp"]) == qp and int(r["stage"]) == 8]
            by_qp_pct[f"qp{qp}"] = round(100.0 * (sum(pht_b) - sum(nat_b)) / max(1.0, sum(nat_b)), 3)
        by_qp_pct["mean_pct"] = round(mean(by_qp_pct.values()), 3)
        overhead[pht_tag] = by_qp_pct

    def _vid_curve(tag: str, video: str, stg: int, metric: str) -> tuple[list[float], list[float]]:
        sub = [r for r in merged if r["tag"] == tag and r["video"] == video and int(r["stage"]) == stg]
        sub.sort(key=lambda x: float(x["mbps"]))
        return [float(x["mbps"]) for x in sub], [float(x[metric]) for x in sub]

    s_ver = "v3" if suite_name == "v3" else "v2"
    bd_vs_native: dict[str, Any] = {}
    for label, tag, stg in (
        (f"pht_ld_{s_ver}_kref1_s1", k1_tag, 1),
        (f"pht_ld_{s_ver}_kref1_s5", k1_tag, 5),
        (f"pht_ld_{s_ver}_kref1_s8", k1_tag, 8),
        (f"pht_ld_{s_ver}_kref5_s5", k5_tag, 5),
        (f"pht_ld_{s_ver}_kref5_s8", k5_tag, 8),
        ("native_hts", "native_hts", 1),
        ("pht_hts_l8_s8", "pht_hts_l8", 8),
        ("sf_adaptive_s7", "sf_adaptive", 7),
        ("x264_zerolatency", "x264_zerolatency", 1),
    ):
        vbdr, bdv, pbdr, bdp = [], [], [], []
        for vn in EXP1_VIDEOS:
            r0, v0 = _vid_curve("native_ld", vn, 1, "vmaf")
            r1, v1 = _vid_curve(tag, vn, stg, "vmaf")
            if len(r0) >= 3 and len(r1) >= 3:
                br_v, q_v = bjontegaard_delta(r0, v0, r1, v1)
                if br_v is not None and np.isfinite(br_v):
                    vbdr.append(float(br_v))
                if q_v is not None and np.isfinite(q_v):
                    bdv.append(float(q_v))
            r0p, p0 = _vid_curve("native_ld", vn, 1, "mean_frame_psnr")
            r1p, p1 = _vid_curve(tag, vn, stg, "mean_frame_psnr")
            if len(r0p) >= 3 and len(r1p) >= 3:
                br_p, q_p = bjontegaard_delta(r0p, p0, r1p, p1)
                if br_p is not None and np.isfinite(br_p):
                    pbdr.append(float(br_p))
                if q_p is not None and np.isfinite(q_p):
                    bdp.append(float(q_p))
        if vbdr:
            bd_vs_native[label] = {
                "vmaf_bd_rate_pct": round(mean(vbdr), 2),
                "bd_vmaf": round(mean(bdv), 3) if bdv else None,
                "psnr_bd_rate_pct": round(mean(pbdr), 2) if pbdr else None,
                "bd_psnr_db": round(mean(bdp), 3) if bdp else None,
                "n_videos": len(vbdr),
            }

    # Per-QP summary across the 8 Exp 1 videos
    per_qp_summary: dict[str, list[dict[str, Any]]] = {}
    for tag in active_tags:
        items_out = []
        stgs = (1,) if tag == nat_tag else (1, 2, 5, 8)
        for qp in (16, 32, 48, 63):
            for stg in stgs:
                sub = [r for r in new_rows if r["tag"] == tag and int(r["qp"]) == qp and int(r["stage"]) == stg]
                if not sub:
                    continue
                items_out.append({
                    "qp": qp,
                    "stage": stg,
                    "mbps": round(mean(float(r["mbps"]) for r in sub), 3),
                    "bytes_per_frame": round(mean(float(r["bytes_per_frame"]) for r in sub), 1),
                    "vmaf": round(mean(float(r["vmaf"]) for r in sub), 2),
                    "psnr_db": round(mean(float(r["mean_frame_psnr"]) for r in sub), 2),
                    "ms_ssim": round(mean(float(r["ms_ssim"]) for r in sub if r["ms_ssim"] is not None), 5),
                    "lpips": round(mean(float(r["lpips"]) for r in sub if r["lpips"] is not None), 4),
                    "dists": round(mean(float(r["dists"]) for r in sub if r["dists"] is not None), 4),
                })
        per_qp_summary[tag] = items_out

    summary = {
        "suite": suite_name,
        "g4_all_prefix_decode_ok": all_ok,
        "g5_full_bitstream_overhead_pct": overhead,
        "bd_rate_vs_native_ld": bd_vs_native,
        "per_qp_8videos": per_qp_summary,
        "throughput_and_vram": {k: tp_map[k] for k in active_tags if k in tp_map},
    }
    (out_dir / "exp1_summary.json").write_text(json.dumps(summary, indent=2))
    _plot_exp1(merged, tp_map, out_dir, suite_name=suite_name)

    md = [f"# Exp 1: Progressive Codec Performance Report (`{suite_name}`)\n"]
    md.append(f"- G4 (`all_prefix_decode_ok`): `{all_ok}`\n")
    md.append("## G5 Full Bitstream Overhead vs `native_ld` (%)\n")
    for t, ov in overhead.items():
        md.append(f"- `{t}`: qp16={ov['qp16']:+.2f}%, qp32={ov['qp32']:+.2f}%, qp48={ov['qp48']:+.2f}%, qp63={ov['qp63']:+.2f}%, mean={ov['mean_pct']:+.2f}%")
    md.append("\n## BD-Rate vs `native_ld` (8 Primary 1080p Test Videos)\n")
    md.append("| Variant | VMAF BD-Rate (%) | BD-VMAF | PSNR BD-Rate (%) | BD-PSNR (dB) |")
    md.append("|---|---:|---:|---:|---:|")
    for k, b in bd_vs_native.items():
        md.append(f"| {k} | {b['vmaf_bd_rate_pct']:+.2f}% | {b['bd_vmaf']:+.3f} | {b['psnr_bd_rate_pct']:+.2f}% | {b['bd_psnr_db']:+.3f} |")
    md.append("\n## Throughput & Peak VRAM (ReadySteadyGo 1080p, QP=48, H100)\n")
    md.append("| Codec | Enc FPS | Dec Full FPS | Dec S1 FPS | Enc P95 (ms) | Dec P95 (ms) | Peak VRAM (MB) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for t in active_tags:
        x = tp_map[t]
        md.append(f"| {t} | {x['enc_fps']:.2f} | {x['dec_full_fps']:.2f} | {x['dec_s1_fps']:.2f} | {x['enc_p95_ms']:.2f} | {x['dec_full_p95_ms']:.2f} | {x['peak_vram_mb']:.1f} |")
    (out_dir / "EXP1_REPORT.md").write_text("\n".join(md) + "\n")


def main() -> int:
    if sys.argv[1:2] == ["worker"]:
        run_worker(sys.argv[2], Path(sys.argv[3]))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/exp1_codec")
    parser.add_argument("--suite", choices=("v2", "v3"), default="v2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    worker_jsons: dict[str, Path] = {}
    for tag in _exp1_tags(args.suite):
        jp = out / f"worker_{tag}.json"
        worker_jsons[tag] = jp
        if args.resume and jp.is_file():
            continue
        cmd = [PY_NATIVE, __file__, "worker", tag, str(jp)]
        print(time.strftime("%F %T"), f"Launching Exp1 worker ({args.suite}): {tag}", flush=True)
        subprocess.run(cmd, env=_worker_env(), check=True, cwd=str(ROOT))

    aggregate_exp1(worker_jsons, out, suite_name=args.suite)
    print(f"EXP1 COMPLETE -> {out / 'exp1_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
