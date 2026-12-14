"""Stage 2 verification: v3 UVG codec RD check + 135-run kernel-UDP validation (synthetic + calibration traces)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from benchmarks.eval_scale_models import bjontegaard_delta
from benchmarks.run_e1_codec_bench import _slice_video, _to_u8_tchw, _vmaf_parallel_batch
from benchmarks.run_rtc_phase2_verify import (
    COHORT_MANIFEST,
    EXT_DUAL,
    FROZEN_CAL_MANIFEST,
    METHOD_SPECS,
    PHT_V3_WEIGHTS,
    PY_NATIVE,
    ROOT,
    _mean_opt,
    build_scenarios,
    run_one_session,
    score_session,
    start_neural_workers,
)

TRACE_MANIFEST = ROOT / "artifacts/dynamic_streaming_eval/manifests/trace_manifest.json"
EXP1_CODEC_DIR = ROOT / "artifacts/rtc_eval/exp1_codec"
RD_CHECK_VIDEOS = ("Beauty", "ReadySteadyGo", "Bosphorus")
RD_V3_TAGS = {
    "pht_ld_v3_kref1_l8": {"backend": "pht_ld", "variant": "drec", "layers": 8, "reference_stage": 1},
    "pht_ld_v3_kref5_l8": {"backend": "pht_ld", "variant": "drec", "layers": 8, "reference_stage": 5},
}

METHODS = (
    "Native_Dynamic_QP_Plus",
    "PHT_v3_FullOnly",
    "ATS_PHT_v2_Adaptive",
    "ATS_PHT_v3_kref1",
    "ATS_PHT_v3_Adaptive",
)
SYNTH_VIDEOS = ("ReadySteadyGo", "Beauty", "mae_lecture")
REAL_VIDEOS = ("ReadySteadyGo", "Beauty")
SYNTH_SCENARIOS = {
    "stable_5mbps_200ms",
    "cliff_10to2_150ms",
    "cliff_5to0p8_150ms",
    "osc_4to0p6_250ms_200ms",
    "loss5_150ms",
}
CAL_TRACE_SLICE = (
    "cal_00_hsdpa_1.txt",
    "cal_01_oboe_trace_157.txt",
    "cal_02_vehicular3G__230.txt",
    "cal_03_vehicular3G__35.txt",
    "cal_04_train_a411.txt",
    "cal_05_train_a671.txt",
)


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["ATS_EXTENSION_DIR"] = EXT_DUAL
    env["PYTHONPATH"] = f"{EXT_DUAL}:{ROOT / 'src'}:{ROOT / 'artifacts/env/native'}:{ROOT}"
    return env


def run_rd_worker(tag: str, out_json: Path, *, max_frames: int = 80, device: str = "cuda:0") -> None:
    import torch

    from adaptivetokstream.backends.contracts import FrameBatch
    from adaptivetokstream.backends.registry import BackendConfig, build_backend
    from adaptivetokstream.cli import _seed
    from adaptivetokstream.media import read_prepared, write_json
    from adaptivetokstream.metrics import QualityMetrics, aggregate_quality

    _seed(272026)
    spec = RD_V3_TAGS[tag]
    cfg = BackendConfig(
        spec["backend"],
        variant=spec["variant"],
        layers=spec["layers"],
        reference_stage=spec["reference_stage"],
        checkpoint=PHT_V3_WEIGHTS,
        device=device,
    )
    backend = build_backend(cfg)
    cohorts = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    vid_map = {r["name"]: r for r in cohorts if r["name"] in RD_CHECK_VIDEOS}

    qm = QualityMetrics(device, perceptual=True, batch_size=8, include_dists=True)
    enc = backend.create_encoder()
    dec = backend.create_decoder(isolated=backend.capabilities.isolate_native_peers)
    rows: list[dict[str, Any]] = []
    stage_cnt = int(backend.capabilities.layers)

    try:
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

        for vname in RD_CHECK_VIDEOS:
            vent = vid_map[vname]
            print(f"[Stage2-RD] {tag} / {vname} ...", flush=True)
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
                    else:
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
                    dec.retire(d.unit_id)

                eval_stages = list(range(1, stage_cnt + 1))
                recs = [stage_recs[s - 1] for s in eval_stages]
                per_stage_q = [aggregate_quality(items) for items in qm.compare_prefixes(arr_ref, recs)]
                vmafs = _vmaf_parallel_batch(f"stage2_rd_{vname}", arr_ref, recs)
                for idx, stg in enumerate(eval_stages):
                    q = per_stage_q[idx]
                    tot_b = int(stage_bytes[stg - 1])
                    rows.append({
                        "tag": tag,
                        "backend": spec["backend"],
                        "variant": spec["variant"],
                        "layers": stage_cnt,
                        "reference_stage": spec["reference_stage"],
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

        bench_v = _slice_video(read_prepared(Path(vid_map["ReadySteadyGo"]["path"])), max_frames)
        arr_b = np.asarray(bench_v.frames[: len(bench_v.pts_us)])
        enc.reset()
        dec.reset()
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
            if not d.is_intra:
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

        tp = {
            "tag": tag,
            "enc_fps": round(1000.0 / float(np.mean(enc_ms_list)), 2),
            "dec_full_fps": round(1000.0 / float(np.mean(dec_full_ms_list)), 2),
            "dec_s1_fps": round(1000.0 / float(np.mean(dec_s1_ms_list)), 2),
            "enc_p95_ms": round(float(np.percentile(enc_ms_list, 95)), 2),
            "dec_full_p95_ms": round(float(np.percentile(dec_full_ms_list, 95)), 2),
            "peak_vram_mb": round(float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)), 1),
        }
    finally:
        enc.close()
        dec.close()

    write_json(out_json, {"rows": rows, "throughput": tp})


def run_rd_check(out_dir: Path, *, resume: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_jsons: dict[str, Path] = {}
    for tag in RD_V3_TAGS:
        jp = out_dir / f"worker_{tag}.json"
        worker_jsons[tag] = jp
        if resume and jp.is_file():
            continue
        subprocess.run([PY_NATIVE, __file__, "worker_rd", tag, str(jp)], env=_worker_env(), check=True, cwd=str(ROOT))

    baseline_jsons = {
        "native_ld": EXP1_CODEC_DIR / "worker_native_ld.json",
        "pht_ld_v2_kref1_l8": EXP1_CODEC_DIR / "worker_pht_ld_v2_kref1_l8.json",
        "pht_ld_v2_kref5_l8": EXP1_CODEC_DIR / "worker_pht_ld_v2_kref5_l8.json",
    }
    rows_by_tag: dict[str, list[dict[str, Any]]] = {}
    tp_map: dict[str, Any] = {}
    for tag, jp in {**baseline_jsons, **worker_jsons}.items():
        obj = json.loads(jp.read_bytes())
        rows_by_tag[tag] = [r for r in obj["rows"] if r["video"] in RD_CHECK_VIDEOS]
        tp_map[tag] = obj["throughput"]

    all_ok = all(bool(r["prefix_decode_ok"]) for t in RD_V3_TAGS for r in rows_by_tag[t])

    def _curve(tag: str, video: str, stg: int, metric: str) -> tuple[list[float], list[float]]:
        sub = [r for r in rows_by_tag[tag] if r["video"] == video and int(r["stage"]) == stg]
        sub.sort(key=lambda x: float(x["mbps"]))
        return [float(x["mbps"]) for x in sub], [float(x[metric]) for x in sub]

    def _bd(anchor_tag: str, anchor_stg: int, test_tag: str, test_stg: int) -> dict[str, Any]:
        vbdr, bdv, pbdr, bdp = [], [], [], []
        for vn in RD_CHECK_VIDEOS:
            r0, v0 = _curve(anchor_tag, vn, anchor_stg, "vmaf")
            r1, v1 = _curve(test_tag, vn, test_stg, "vmaf")
            if len(r0) >= 3 and len(r1) >= 3:
                br_v, q_v = bjontegaard_delta(r0, v0, r1, v1)
                if br_v is not None and np.isfinite(br_v):
                    vbdr.append(float(br_v))
                if q_v is not None and np.isfinite(q_v):
                    bdv.append(float(q_v))
            r0p, p0 = _curve(anchor_tag, vn, anchor_stg, "mean_frame_psnr")
            r1p, p1 = _curve(test_tag, vn, test_stg, "mean_frame_psnr")
            if len(r0p) >= 3 and len(r1p) >= 3:
                br_p, q_p = bjontegaard_delta(r0p, p0, r1p, p1)
                if br_p is not None and np.isfinite(br_p):
                    pbdr.append(float(br_p))
                if q_p is not None and np.isfinite(q_p):
                    bdp.append(float(q_p))
        return {
            "vmaf_bd_rate_pct": round(mean(vbdr), 2) if vbdr else None,
            "bd_vmaf": round(mean(bdv), 3) if bdv else None,
            "psnr_bd_rate_pct": round(mean(pbdr), 2) if pbdr else None,
            "bd_psnr_db": round(mean(bdp), 3) if bdp else None,
        }

    bd_vs_native = {
        label: _bd("native_ld", 1, tag, stg)
        for label, tag, stg in (
            ("pht_ld_v2_kref1_s1", "pht_ld_v2_kref1_l8", 1),
            ("pht_ld_v2_kref1_s5", "pht_ld_v2_kref1_l8", 5),
            ("pht_ld_v2_kref1_s8", "pht_ld_v2_kref1_l8", 8),
            ("pht_ld_v3_kref1_s1", "pht_ld_v3_kref1_l8", 1),
            ("pht_ld_v3_kref1_s5", "pht_ld_v3_kref1_l8", 5),
            ("pht_ld_v3_kref1_s8", "pht_ld_v3_kref1_l8", 8),
            ("pht_ld_v2_kref5_s5", "pht_ld_v2_kref5_l8", 5),
            ("pht_ld_v2_kref5_s8", "pht_ld_v2_kref5_l8", 8),
            ("pht_ld_v3_kref5_s5", "pht_ld_v3_kref5_l8", 5),
            ("pht_ld_v3_kref5_s8", "pht_ld_v3_kref5_l8", 8),
        )
    }
    bd_v3_vs_v2 = {
        "kref1_s1": _bd("pht_ld_v2_kref1_l8", 1, "pht_ld_v3_kref1_l8", 1),
        "kref1_s5": _bd("pht_ld_v2_kref1_l8", 5, "pht_ld_v3_kref1_l8", 5),
        "kref1_s8": _bd("pht_ld_v2_kref1_l8", 8, "pht_ld_v3_kref1_l8", 8),
        "kref5_s1": _bd("pht_ld_v2_kref5_l8", 1, "pht_ld_v3_kref5_l8", 1),
        "kref5_s5": _bd("pht_ld_v2_kref5_l8", 5, "pht_ld_v3_kref5_l8", 5),
        "kref5_s8": _bd("pht_ld_v2_kref5_l8", 8, "pht_ld_v3_kref5_l8", 8),
    }

    overhead: dict[str, Any] = {}
    for pht_tag in ("pht_ld_v2_kref1_l8", "pht_ld_v3_kref1_l8", "pht_ld_v2_kref5_l8", "pht_ld_v3_kref5_l8"):
        by_qp_pct: dict[str, float] = {}
        for qp in (16, 32, 48, 63):
            nat_b = [float(r["total_bytes"]) for r in rows_by_tag["native_ld"] if int(r["qp"]) == qp]
            pht_b = [float(r["total_bytes"]) for r in rows_by_tag[pht_tag] if int(r["qp"]) == qp and int(r["stage"]) == 8]
            by_qp_pct[f"qp{qp}"] = round(100.0 * (sum(pht_b) - sum(nat_b)) / max(1.0, sum(nat_b)), 3)
        by_qp_pct["mean_pct"] = round(mean(by_qp_pct.values()), 3)
        overhead[pht_tag] = by_qp_pct

    per_qp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tag in ("native_ld", "pht_ld_v2_kref1_l8", "pht_ld_v3_kref1_l8", "pht_ld_v2_kref5_l8", "pht_ld_v3_kref5_l8"):
        stgs = (1,) if tag == "native_ld" else (1, 5, 8)
        for qp in (16, 32, 48, 63):
            for stg in stgs:
                sub = [r for r in rows_by_tag[tag] if int(r["qp"]) == qp and int(r["stage"]) == stg]
                if sub:
                    per_qp[tag].append({
                        "qp": qp,
                        "stage": stg,
                        "bytes_per_frame": round(mean(float(r["bytes_per_frame"]) for r in sub), 1),
                        "vmaf": round(mean(float(r["vmaf"]) for r in sub), 2),
                        "psnr_db": round(mean(float(r["mean_frame_psnr"]) for r in sub), 2),
                    })

    summary = {
        "videos": list(RD_CHECK_VIDEOS),
        "g4_all_prefix_decode_ok": all_ok,
        "g5_full_overhead_pct": overhead,
        "bd_rate_vs_native_ld": bd_vs_native,
        "bd_rate_v3_vs_v2": bd_v3_vs_v2,
        "per_qp": dict(per_qp),
        "throughput": tp_map,
    }
    (out_dir / "v3_codec_rd_check.json").write_text(json.dumps(summary, indent=2))

    md = ["# Stage 2 Codec RD Check: `pht_ld_v3_dual` vs `pht_ld_v2` vs `native_ld`\n"]
    md.append(f"- Videos: `{', '.join(RD_CHECK_VIDEOS)}` (80 frames/QP) | G4 (`all_prefix_decode_ok`): `{all_ok}`\n")
    md.append("## BD-Rate vs `native_ld`\n")
    md.append("| Variant | VMAF BD-Rate (%) | BD-VMAF | PSNR BD-Rate (%) | BD-PSNR (dB) |")
    md.append("|---|---:|---:|---:|---:|")
    for k, b in bd_vs_native.items():
        md.append(f"| {k} | {b['vmaf_bd_rate_pct']:+.2f}% | {b['bd_vmaf']:+.3f} | {b['psnr_bd_rate_pct']:+.2f}% | {b['bd_psnr_db']:+.3f} |")
    md.append("\n## BD-Rate: `pht_ld_v3` vs `pht_ld_v2` (negative = v3 improves)\n")
    md.append("| Variant | VMAF BD-Rate (%) | BD-VMAF | PSNR BD-Rate (%) | BD-PSNR (dB) |")
    md.append("|---|---:|---:|---:|---:|")
    for k, b in bd_v3_vs_v2.items():
        md.append(f"| {k} | {b['vmaf_bd_rate_pct']:+.2f}% | {b['bd_vmaf']:+.3f} | {b['psnr_bd_rate_pct']:+.2f}% | {b['bd_psnr_db']:+.3f} |")
    md.append("\n## Throughput & G5 Full Overhead vs `native_ld`\n")
    md.append("| Codec | Enc FPS | Dec Full FPS | Dec S1 FPS | G5 Overhead% |")
    md.append("|---|---:|---:|---:|---:|")
    for t in ("native_ld", "pht_ld_v2_kref1_l8", "pht_ld_v3_kref1_l8", "pht_ld_v2_kref5_l8", "pht_ld_v3_kref5_l8"):
        x = tp_map[t]
        ov = "0.00%" if t == "native_ld" else f"{overhead[t]['mean_pct']:+.2f}%"
        md.append(f"| {t} | {x['enc_fps']:.2f} | {x['dec_full_fps']:.2f} | {x['dec_s1_fps']:.2f} | {ov} |")
    (out_dir / "V3_CODEC_RD_CHECK.md").write_text("\n".join(md) + "\n")
    return summary


def _cal_trace_lookup() -> dict[str, dict[str, Any]]:
    tm = json.loads(TRACE_MANIFEST.read_bytes())
    return {it["name"]: it for it in tm.get("calibration_traces", [])}


def build_jobs(
    trace_dir: Path,
    video_map: dict[str, str],
    *,
    methods: tuple[str, ...] = METHODS,
    scenario_filter: set[str] | None = None,
    seed: int = 20261231,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    jobs: list[dict[str, Any]] = []

    def _sc_ok(name: str) -> bool:
        if not scenario_filter:
            return True
        return name in scenario_filter or any(tok in name for tok in scenario_filter)

    synth_raw = [sc for sc in build_scenarios(trace_dir, profile="phase2c") if sc["scenario"] in SYNTH_SCENARIOS]
    synth_blocks = [(sc, v) for sc in synth_raw for v in SYNTH_VIDEOS]
    rng.shuffle(synth_blocks)
    for sc, vname in synth_blocks:
        sc_name = sc["scenario"]
        if sc_name == "cliff_10to2_150ms":
            sc_name = "cliff_10to2_150ms_p1"
        elif sc_name == "cliff_5to0p8_150ms":
            sc_name = "cliff_5to0p8_150ms_p1"
        if not _sc_ok(sc_name):
            continue
        m_list = list(methods)
        rng.shuffle(m_list)
        for m in m_list:
            spec = METHOD_SPECS[m]
            jobs.append({
                "suite": "synthetic",
                "profile": "stage2_synth",
                "scenario": sc_name,
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec["codec_key"],
                "group": f"synthetic/{sc_name}/{vname}",
                "trace_path": sc["trace_path"],
                "constant_mbps": sc["constant_mbps"],
                "initial_mbps": sc["initial_mbps"],
                "delay_ms": sc["delay_ms"],
                "rtt_ms": 30.0,
                "jitter_ms": 5.0,
                "queue_ms": 80.0,
                "loss_pct": sc["loss_pct"],
                "phase_offset_s": sc["phase_offset_s"],
                "burst_cross_traffic": sc["burst_cross_traffic"],
                "timeout_s": 180.0,
            })

    cmap = _cal_trace_lookup()
    cal_blocks = [(tname, v) for tname in CAL_TRACE_SLICE for v in REAL_VIDEOS]
    rng.shuffle(cal_blocks)
    for tname, vname in cal_blocks:
        sc_name = f"cal_{tname}"
        if not _sc_ok(sc_name):
            continue
        ent = cmap.get(tname, {})
        tpath = ROOT / "artifacts/dynamic_streaming_eval/traces/calibration" / tname
        assert tpath.is_file(), f"Missing calibration trace: {tpath}"
        m_list = list(methods)
        rng.shuffle(m_list)
        for m in m_list:
            spec = METHOD_SPECS[m]
            jobs.append({
                "suite": "cal_real",
                "profile": "stage2_cal_real",
                "scenario": f"cal_{tname}",
                "video": vname,
                "video_path": video_map[vname],
                "method": m,
                "runner": spec["runner"],
                "codec_key": spec["codec_key"],
                "group": f"cal_real/{tname}/{vname}",
                "trace_path": str(tpath),
                "constant_mbps": float(ent.get("mean_mbps", 2.0)),
                "initial_mbps": min(3.0, max(0.5, float(ent.get("mean_mbps", 2.0)))),
                "delay_ms": 150,
                "rtt_ms": float(ent.get("rtt_ms", 30.0)),
                "jitter_ms": float(ent.get("jitter_ms", 5.0)),
                "queue_ms": 80.0,
                "loss_pct": 0.0,
                "phase_offset_s": 0.0,
                "burst_cross_traffic": None,
                "timeout_s": 180.0,
            })
    return jobs


def _score_stage2(folder: Path, video: Any, ref_yuv: Path, cal_manifest: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    row = score_session(folder, video, ref_yuv, cal_manifest)
    tx = json.loads((folder / "sender/sender.json").read_bytes())
    krefs = [
        int(e["reference_stage"])
        for e in tx.get("events", [])
        if e.get("kind") == "ENCODING_PLAN" and not e.get("intra")
    ]
    n_k = len(krefs)
    row["suite"] = job["suite"]
    row["k1_frac"] = round(sum(1 for k in krefs if k == 1) / n_k, 4) if n_k else None
    row["k5_frac"] = round(sum(1 for k in krefs if k == 5) / n_k, 4) if n_k else None
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(row))
    tmp.replace(folder / "summary.json")
    return row


def aggregate_stage2(out_dir: Path, *, methods: tuple[str, ...] = METHODS) -> dict[str, Any]:
    rows = [
        json.loads(sp.read_bytes())
        for sp in sorted(out_dir.rglob("summary.json"))
        if sp.parent != out_dir
    ]
    present = {r["method"] for r in rows}
    active_methods = tuple(m for m in methods if m in present) or methods
    by_suite_method: dict[str, dict[str, dict[str, Any]]] = {}
    by_sc_method: dict[str, dict[str, dict[str, Any]]] = {}
    for suite_name in ("synthetic", "cal_real"):
        sub = [r for r in rows if r.get("suite") == suite_name]
        by_suite_method[suite_name] = {}
        for m in active_methods:
            items = [r for r in sub if r["method"] == m]
            if not items:
                continue
            by_suite_method[suite_name][m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
                "k1_frac": _mean_opt([x.get("k1_frac") for x in items]),
                "k5_frac": _mean_opt([x.get("k5_frac") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }
    for sc in sorted({r["scenario"] for r in rows}):
        by_sc_method[sc] = {}
        for m in active_methods:
            items = [r for r in rows if r["scenario"] == sc and r["method"] == m]
            if not items:
                continue
            by_sc_method[sc][m] = {
                "n": len(items),
                "mean_vmaf": _mean_opt([x["mean_vmaf"] for x in items]),
                "playback_fps": _mean_opt([x["playback_fps"] for x in items]),
                "deadline_miss_rate": _mean_opt([x["deadline_miss_rate"] for x in items]),
                "l_e2e_age_p95_ms": _mean_opt([x["l_e2e_age_p95_ms"] for x in items]),
                "eta_useful": _mean_opt([x["eta_useful"] for x in items]),
                "k1_frac": _mean_opt([x.get("k1_frac") for x in items]),
                "k5_frac": _mean_opt([x.get("k5_frac") for x in items]),
                "qoe": _mean_opt([x["qoe"] for x in items]),
            }

    summary = {
        "total_runs": len(rows),
        "all_audit_zero": all(r["audit_zero_reads"] for r in rows),
        "all_rc_zero": all(r["tx_rc"] == 0 and r["rx_rc"] == 0 for r in rows),
        "by_suite_method": by_suite_method,
        "by_scenario_method": by_sc_method,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    md = ["# Stage 2 Verification Report: `pht_ld_v3_dual` + Fixed Adaptive `k_ref` (No Test Traces)\n"]
    md.append(f"- Total runs: **{len(rows)}** | `all_audit_zero`: `{summary['all_audit_zero']}` | `all_rc_zero`: `{summary['all_rc_zero']}`\n")
    for sname in ("synthetic", "cal_real"):
        if not by_suite_method.get(sname):
            continue
        md.append(f"## Pooled Suite: `{sname}`\n")
        md.append("| Method | N | VMAF | FPS | DMR | Age95 (ms) | Eta | k1% | k5% | QoE | dQoE vs Native+ | dQoE vs FullOnly_v3 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        nat = by_suite_method.get(sname, {}).get("Native_Dynamic_QP_Plus")
        full = by_suite_method.get(sname, {}).get("PHT_v3_FullOnly")
        for m in active_methods:
            x = by_suite_method.get(sname, {}).get(m)
            if not x:
                continue
            k1s = f"{100 * x['k1_frac']:.1f}%" if x["k1_frac"] is not None else "—"
            k5s = f"{100 * x['k5_frac']:.1f}%" if x["k5_frac"] is not None else "—"
            dn = f"{x['qoe'] - nat['qoe']:+.4f}" if nat else "—"
            df = f"{x['qoe'] - full['qoe']:+.4f}" if full else "—"
            md.append(
                f"| {m} | {x['n']} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | "
                f"{x['deadline_miss_rate']:.4f} | {x['l_e2e_age_p95_ms']!s} | {x['eta_useful']:.3f} | "
                f"{k1s} | {k5s} | {x['qoe']:+.4f} | {dn} | {df} |"
            )
        md.append("")
    md.append("## Per-Scenario Detail\n")
    for sc, mmap in by_sc_method.items():
        md.append(f"### `{sc}`\n")
        md.append("| Method | VMAF | FPS | DMR | Age95 (ms) | Eta | k1% | k5% | QoE |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in active_methods:
            x = mmap.get(m)
            if not x:
                continue
            k1s = f"{100 * x['k1_frac']:.1f}%" if x["k1_frac"] is not None else "—"
            k5s = f"{100 * x['k5_frac']:.1f}%" if x["k5_frac"] is not None else "—"
            md.append(
                f"| {m} | {x['mean_vmaf']:.2f} | {x['playback_fps']:.2f} | {x['deadline_miss_rate']:.4f} | "
                f"{x['l_e2e_age_p95_ms']!s} | {x['eta_useful']:.3f} | {k1s} | {k5s} | {x['qoe']:+.4f} |"
            )
        md.append("")
    (out_dir / "STAGE2_REPORT.md").write_text("\n".join(md) + "\n")
    return summary


def run_net_verify(
    out_dir: Path,
    *,
    methods: tuple[str, ...] = METHODS,
    scenario_filter: set[str] | None = None,
) -> dict[str, Any]:
    from benchmarks import dynamic_eval_common as common
    from benchmarks import run_level2_kernel_tcp_suite as suite

    cohort = json.loads(COHORT_MANIFEST.read_bytes())["streaming_test"]
    video_map = {r["name"]: r["path"] for r in cohort if r["name"] in SYNTH_VIDEOS}
    videos = {k: suite.read_prepared(Path(vp)) for k, vp in video_map.items()}
    cal_manifest = json.loads(FROZEN_CAL_MANIFEST.read_bytes())

    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="rtc-st2-", dir="/dev/shm")))
        jobs = build_jobs(scratch / "traces", video_map, methods=methods, scenario_filter=scenario_filter)
        todo = [j for j in jobs if not (out_dir / j["group"] / j["method"] / "summary.json").is_file()]
        if todo:
            common.REF_YUV_CACHE = scratch
            refs = {k: common.cached_ref_yuv(v, k) for k, v in videos.items()}
            active_codecs = {j["codec_key"] for j in todo if j["runner"] == "neural"}
            if active_codecs:
                start_neural_workers(stack, scratch, active_codec_keys=active_codecs)
            pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=2))
            pending = []
            for idx, job in enumerate(todo, 1):
                folder = out_dir / job["group"] / job["method"]
                print(time.strftime("%F %T"), idx, "/", len(todo), job["group"], job["method"], flush=True)
                if not (folder / "net_ledger.json").exists():
                    run_one_session(folder, job, scratch)
                pending.append(pool.submit(_score_stage2, folder, videos[job["video"]], refs[job["video"]], cal_manifest, job))
                if len(pending) >= 3:
                    pending.pop(0).result()
            for fut in pending:
                fut.result()

    return aggregate_stage2(out_dir, methods=methods)


def main() -> int:
    if sys.argv[1:2] == ["worker_rd"]:
        run_rd_worker(sys.argv[2], Path(sys.argv[3]))
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/rtc_eval/stage2_verify")
    parser.add_argument("--mode", choices=("all", "rd_check", "net_verify"), default="all")
    parser.add_argument("--methods", default="")
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip()) if args.methods else METHODS
    scenario_filter = {s.strip() for s in args.scenarios.split(",") if s.strip()} if args.scenarios else None

    if args.mode in ("all", "rd_check"):
        rd = run_rd_check(out_dir, resume=args.resume)
        print(f"STAGE2 RD CHECK DONE: g4={rd['g4_all_prefix_decode_ok']}", flush=True)
    if args.mode in ("all", "net_verify"):
        summary = run_net_verify(out_dir, methods=methods, scenario_filter=scenario_filter)
        print(
            f"STAGE2 COMPLETE: {summary['total_runs']} runs, "
            f"all_audit_zero={summary['all_audit_zero']}, all_rc_zero={summary['all_rc_zero']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
