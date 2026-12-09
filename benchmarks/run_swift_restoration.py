"""Train restored Swift NSDI'22 components (CABAC + icodec) and run Track A / B benchmarks."""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import VideoAssetLadder, encode_video_ladder
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display, diagnostic_telemetry
from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from adaptivetokstream.simulator import Simulation, make_hello, scheduler_for
from benchmarks.baselines.abr import SegmentManifest, SegmentRep, simulate_vod_abr
from benchmarks.baselines.shvc import build_shvc_vod_ladder
from benchmarks.baselines.swift_official import (
    build_swift_restored_vod_ladders,
    finetune_swift_hierarchy_cabac,
    train_swift_icodec,
)
from benchmarks.portable_statistics import swift_vod_qoe

ROOT = Path(__file__).resolve().parents[1]
UVG7_NAMES = (
    "Beauty",
    "Bosphorus",
    "HoneyBee",
    "Jockey",
    "ReadySteadyGo",
    "ShakeNDry",
    "YachtRide",
)


def _default_train_roots() -> list[Path]:
    base = Path.home() / "CP-AdapTok/data/large_scale"
    return [base / "reds/train", base / "davis2017/train"]


def _trace_mean_mbps(trace: BandwidthTrace) -> float:
    return float(np.mean(trace.mbps)) if len(trace.mbps) else 0.0


def _score_abr_row(
    method: str,
    video_name: str,
    tname: str,
    res: dict[str, Any],
    qoe_cal: dict[str, Any],
) -> dict[str, Any]:
    dq = res["actual_displayed_quality"]
    q_fid = swift_vod_qoe(res, quality_metric="psnr")
    q_perc = swift_vod_qoe(res, quality_metric="perceptual", calibration=qoe_cal)
    return {
        "method": method,
        "video": video_name,
        "trace": tname,
        "mode": "vod",
        "swift_qoe_psnr": round(q_fid, 4),
        "swift_qoe_perceptual": round(q_perc, 4),
        "mean_psnr_db": round(dq["mean_frame_psnr"], 3),
        "pooled_psnr_db": round(dq["pooled_psnr"], 3),
        "ms_ssim": round(dq["ms_ssim"], 4),
        "lpips": round(dq["lpips"], 4),
        "dists": round(dq["dists"], 4),
        "playback_fps": round(res["playback_fps"], 2),
        "rebuffer_ratio": round(res["rebuffer_ratio"], 4),
        "stall_s": round(res["stall_seconds"], 3),
        "actual_sent_mbps": res["actual_sent_mbps"],
        "bandwidth_utilization": res["bandwidth_utilization"],
        "wasted_bytes_ratio": 0.0,
        "upgraded_segments": res.get("upgraded_segments", 0),
    }


def _stage_train_codec(args: argparse.Namespace) -> None:
    ckpt_root = args.restored_ckpts
    train_roots = args.train_roots or _default_train_roots()

    train_swift_icodec(
        train_roots, ckpt_root, steps=args.icodec_steps, device=args.device,
    )
    for h in (0, 1, 2):
        finetune_swift_hierarchy_cabac(
            h, None, train_roots, ckpt_root,
            steps=args.vcii_steps, device=args.device,
        )

    # Encode ShakeNDry first as a gate check before encoding remaining 6 UVG videos
    metrics = QualityMetrics(args.device, perceptual=True, batch_size=4)
    vpath = Path("artifacts/data/uvg/ShakeNDry")
    video = read_prepared(vpath)
    ladders = build_swift_restored_vod_ladders(
        video, ckpt_root, Path("artifacts/paper_v2/ladders/ShakeNDry"), metrics,
        vcii_steps=args.vcii_steps, icodec_steps=args.icodec_steps,
        segment_frame_list=(60, 150), device=args.device,
    )
    for sf, segs in ladders.items():
        total_dur = sum(s.duration_s for s in segs)
        print(f"=== ShakeNDry Swift-Restored (seg_frames={sf}, segs={len(segs)}) ===")
        for lvl in range(len(segs[0].reps)):
            b = sum(s.reps[lvl].bytes for s in segs)
            mbps = b * 8.0 / total_dur / 1e6
            psnr = float(np.mean([s.reps[lvl].psnr_db for s in segs]))
            ssim = float(np.mean([s.reps[lvl].ms_ssim for s in segs]))
            lpips = float(np.mean([s.reps[lvl].lpips for s in segs]))
            print(f"  L{lvl}: {mbps:6.3f} Mbps | PSNR={psnr:5.2f} dB | MS-SSIM={ssim:.4f} | LPIPS={lpips:.4f}")


def _build_fcc_broadband_panel(panel_path: Path) -> list[tuple[str, Path]]:
    if panel_path.exists():
        data = json.loads(panel_path.read_bytes())
        return [(item["name"], Path(item["path"])) for item in data["traces"]]
    cands: list[tuple[float, str, str]] = []
    for f in sorted(glob.glob("third_party/swift/streamer/datasets/test/*")):
        p = Path(f)
        if not p.is_file():
            continue
        vals = [float(line.split()[1]) for line in p.read_text().splitlines() if len(line.split()) >= 2]
        if not vals or min(vals) < 1.0:
            continue
        try:
            BandwidthTrace.from_swift(p, Path("third_party/swift"))
        except ValueError:
            continue
        cands.append((float(np.mean(vals)), p.name, f))
    cands.sort(key=lambda x: x[0])
    # Deterministic 20-trace stratified sample across sorted min>=1Mbps test traces
    idx = np.linspace(0, len(cands) - 1, 20, dtype=int)
    selected = [
        {"name": cands[i][1], "path": cands[i][2], "mean_mbps": round(cands[i][0], 4)}
        for i in idx
    ]
    panel_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(panel_path, {
        "schema": "swift-fcc-min1mbps-strat20",
        "pool_size": len(cands),
        "mean_mbps": round(float(np.mean([x["mean_mbps"] for x in selected])), 3),
        "traces": selected,
    })
    return [(item["name"], Path(item["path"])) for item in selected]


def _load_traces(panel_dir: Path, trace_set: str) -> list[tuple[str, Path]]:
    panel = json.loads((panel_dir / "panel_manifest.json").read_bytes())
    return [(item["name"], Path(item["path"])) for item in panel[trace_set]]


def _loop_segments(segs: list[SegmentManifest], repeat: int) -> list[SegmentManifest]:
    out: list[SegmentManifest] = []
    idx = 0
    for _ in range(repeat):
        for s in segs:
            out.append(SegmentManifest(index=idx, duration_s=s.duration_s, frames=s.frames, reps=s.reps))
            idx += 1
    return out


def _run_track_a(
    ladders_by_video: dict[str, dict[int, list[SegmentManifest]]],
    qoe_cal: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    out_summary: dict[str, Any] = {"shakendry": {}, "uvg7": {}}
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    # 1. ShakeNDry 20-trace VOD (N1_broadband, N2_mobile, N3_stress)
    sd_panel_dir = Path("artifacts/paper/panel_v2")
    sd_segs = ladders_by_video["ShakeNDry"][60]
    for panel in ("N1_broadband", "N2_mobile", "N3_stress"):
        traces = _load_traces(sd_panel_dir, panel)
        panel_rows: list[dict[str, Any]] = []
        for tname, tpath in traces:
            trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
            t_mean = _trace_mean_mbps(trace)
            res_wf = simulate_vod_abr(
                sd_segs, trace, strategy="swift_waterfill",
                rtt_ms=40.0, buffer_max_s=16.0, init_buffer_s=2.0,
                layered_delta=True, trace_mean_mbps=t_mean,
            )
            panel_rows.append(_score_abr_row("B5_swift_restored_waterfill", "ShakeNDry", tname, res_wf, qoe_cal))

        write_csv(output_dir / f"shakendry_{panel}.csv", panel_rows)
        all_rows.extend(panel_rows)
        out_summary["shakendry"][panel] = {
            m: {
                "runs": len([r for r in panel_rows if r["method"] == m]),
                "swift_qoe_psnr_mean": round(float(np.mean([r["swift_qoe_psnr"] for r in panel_rows if r["method"] == m])), 4),
                "rebuffer_ratio_mean": round(float(np.mean([r["rebuffer_ratio"] for r in panel_rows if r["method"] == m])), 4),
                "mean_psnr_db": round(float(np.mean([r["mean_psnr_db"] for r in panel_rows if r["method"] == m])), 3),
                "sent_mbps_mean": round(float(np.mean([r["actual_sent_mbps"] for r in panel_rows if r["method"] == m])), 3),
            }
            for m in sorted({r["method"] for r in panel_rows})
        }

    # 2. All 7 UVG-7 x Stratified N1/N2/N3_strat6 (42 runs/panel)
    uvg_panel_dir = Path("artifacts/scale_eval/panel_scale")
    for spanel in ("N1_strat6", "N2_strat6", "N3_strat6"):
        traces = _load_traces(uvg_panel_dir, spanel)
        panel_rows = []
        for vname in UVG7_NAMES:
            segs = ladders_by_video[vname][60]
            for tname, tpath in traces:
                trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
                t_mean = _trace_mean_mbps(trace)
                res_wf = simulate_vod_abr(
                    segs, trace, strategy="swift_waterfill",
                    rtt_ms=40.0, buffer_max_s=16.0, init_buffer_s=2.0,
                    layered_delta=True, trace_mean_mbps=t_mean,
                )
                panel_rows.append(_score_abr_row("B5_swift_restored_waterfill", vname, tname, res_wf, qoe_cal))
        write_csv(output_dir / f"uvg7_{spanel}.csv", panel_rows)
        all_rows.extend(panel_rows)
        out_summary["uvg7"][spanel] = {
            m: {
                "runs": len([r for r in panel_rows if r["method"] == m]),
                "swift_qoe_psnr_mean": round(float(np.mean([r["swift_qoe_psnr"] for r in panel_rows if r["method"] == m])), 4),
                "rebuffer_ratio_mean": round(float(np.mean([r["rebuffer_ratio"] for r in panel_rows if r["method"] == m])), 4),
                "mean_psnr_db": round(float(np.mean([r["mean_psnr_db"] for r in panel_rows if r["method"] == m])), 3),
                "sent_mbps_mean": round(float(np.mean([r["actual_sent_mbps"] for r in panel_rows if r["method"] == m])), 3),
            }
            for m in sorted({r["method"] for r in panel_rows})
        }
    return out_summary


def _run_track_b(
    args: argparse.Namespace,
    ladders_by_video: dict[str, dict[int, list[SegmentManifest]]],
    qoe_cal: dict[str, Any],
    *,
    reuse_cached_pht: bool = False,
) -> dict[str, Any]:
    """Track B: 60s seamlessly looped ShakeNDry (5s segs, 30s buffer) on Swift §6.1 FCC min>=1Mbps panel."""
    panel_path = Path("artifacts/scale_eval/panel_scale/swift_fcc_broadband_20.json")
    traces = _build_fcc_broadband_panel(panel_path)
    metrics = QualityMetrics(args.device, perceptual=True, batch_size=4)
    sd_path = Path("artifacts/data/uvg/ShakeNDry")
    source_300 = read_prepared(sd_path)
    repeat = 6  # 60 seconds = 1800 frames = 12 segments x 5s

    # Build/load 5s-segment ladders for external baselines
    hevc_150 = json.loads(Path("artifacts/paper_v2/ladders/ShakeNDry/hevc_swift5_seg150_ladder.json").read_bytes())
    hevc_segs = [
        SegmentManifest(s["index"], s["duration_s"], s["frames"], tuple(SegmentRep(**r) for r in s["reps"]))
        for s in hevc_150["segments"]
    ]
    shvc_segs = build_shvc_vod_ladder(
        source_300, Path("artifacts/paper_v2/shvc_grad_N1_broadband/ladders/ShakeNDry"), metrics,
        segment_frames=150, gop_frames=30, workers=10,
    )

    swift_res_60s = _loop_segments(ladders_by_video["ShakeNDry"][150], repeat)
    hevc_60s = _loop_segments(hevc_segs, repeat)
    shvc_60s = _loop_segments(shvc_segs, repeat)

    rows: list[dict[str, Any]] = []
    for tname, tpath in traces:
        trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
        t_mean = _trace_mean_mbps(trace)
        specs = [
            ("B5_swift_restored_waterfill", swift_res_60s, "swift_waterfill", True),
            ("B1_bola_hevc_swift5", hevc_60s, "bola", False),
            ("B2_robust_mpc_hevc_swift5", hevc_60s, "robust_mpc", False),
            ("B4_grad_shvc_authentic", shvc_60s, "grad", True),
        ]
        for method, segs, strat, delta in specs:
            res = simulate_vod_abr(
                segs, trace, strategy=strat, rtt_ms=40.0, buffer_max_s=30.0, init_buffer_s=2.0,
                layered_delta=delta, trace_mean_mbps=t_mean,
            )
            rows.append(_score_abr_row(method, "ShakeNDry_60s", tname, res, qoe_cal))

    track_b_csv = Path("artifacts/scale_eval/streaming/swift_restored_track_a/track_b_60s.csv")
    from benchmarks.aggregate_scale_streaming import _load_csv_rows, _summarize_group

    if reuse_cached_pht and track_b_csv.is_file():
        expected_traces = {tn for tn, _ in traces}
        cached_pht = [
            {**r, "upgraded_segments": int(float(r.get("upgraded_segments", 0)))}
            for r in _load_csv_rows(track_b_csv)
            if r["method"] in ("pht_hts_protected", "pht_ld_protected")
        ]
        assert len(cached_pht) == 2 * len(traces), f"Expected {2 * len(traces)} PHT rows, found {len(cached_pht)}"
        assert {r["trace"] for r in cached_pht} == expected_traces, "Cached PHT traces differ from panel"
        rows.extend(cached_pht)
    else:
        # Authentic 60s pre-encode + packet-level simulation for PHT-Tok-HT-S and PHT-Tok-LD
        pts_1800 = tuple(round(i * 1_000_000 / 30.0) for i in range(len(source_300.frames) * repeat))
        frames_1800 = np.concatenate([source_300.frames] * repeat, axis=0)
        meta_1800 = dict(source_300.metadata)
        meta_1800["frames_sha256"] = f"{source_300.metadata['frames_sha256']}_x{repeat}"
        prep_1800 = PreparedVideo(source_300.path, frames_1800, pts_1800, source_300.fps, meta_1800)
        track_b_metrics = QualityMetrics(args.device, perceptual=True, batch_size=16)
        frame_score_cache: dict[tuple[Any, ...], dict[str, float]] = {}

        for bname, ladder_60s_dir, prior_file in (
            ("pht_hts_protected", Path("artifacts/scale_eval/streaming/multi_qp_assets_hts_60s/ShakeNDry/multi_qp_gop65"),
             Path("artifacts/scale_eval/streaming/cal_pht_hts_protected/stage-prior.json")),
            ("pht_ld_protected", Path("artifacts/scale_eval/streaming/multi_qp_assets_ld_60s/ShakeNDry/multi_qp_gop65"),
             Path("artifacts/scale_eval/streaming/cal_pht_ld_protected_fp16/stage-prior.json")),
        ):
            backend_key = "pht_hts" if bname == "pht_hts_protected" else "pht_ld"
            backend = build_backend(BackendConfig(backend_key, variant="fp16", layers=8, device=args.device))
            if (ladder_60s_dir / "ladder.json").is_file():
                ladder_60s = VideoAssetLadder.load(ladder_60s_dir)
            else:
                ladder_60s = encode_video_ladder(
                    prep_1800,
                    backend,
                    ladder_60s_dir,
                    qps=(16, 32, 48, 63),
                    gop_frames=65,
                    effective={"backend": backend_key, "variant": "fp16", "layers": 8},
                )
            decoder = backend.create_decoder(isolated=False)
            try:
                for tname, tpath in traces:
                    trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
                    opts = Config(
                        codec=BackendConfig(backend_key, variant="fp16", layers=8, device=args.device),
                        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0, trace_path=tpath),
                        streaming=StreamingConfig(
                            mode="vod", policy="vod_waterfill", delay_ms=2000,
                            buffer_max_s=30.0, vod_safe_buffer_s=4.0, horizon_ms=4000, shared_gpu=False,
                        ),
                        seed=272026,
                    ).validate()
                    hello = make_hello(opts, backend, None, prep_1800, asset_ladder=ladder_60s)
                    sched = scheduler_for(opts, prior_file, None, hello=hello, asset_key=ladder_60s.cache_key)
                    decoder.reset()
                    displayed_hwc: list[np.ndarray] = []

                    def _sink(rgb_hwc: np.ndarray, _pts: int) -> None:
                        displayed_hwc.append(rgb_hwc)

                    report = Simulation(
                        opts, hello, backend, sched, trace, None, prep_1800, sink=_sink,
                        decoder=decoder, asset_ladder=ladder_60s,
                    ).run()
                    display = report["playback"]
                    assert len(displayed_hwc) == len(display), f"Rendered {len(displayed_hwc)} != {len(display)}"
                    keys = [
                        (bname, idx_f, ev["qp"], ev["stage"], ev["displayed_from"], hash(displayed_hwc[idx_f][::16, ::16].tobytes()))
                        for idx_f, ev in enumerate(display)
                    ]
                    missing = [i for i, k in enumerate(keys) if k not in frame_score_cache]
                    if missing:
                        ref_batch = prep_1800.frames[missing]
                        rec_batch = np.stack([displayed_hwc[i].transpose(2, 0, 1) for i in missing], axis=0)
                        for i, q_row in zip(missing, track_b_metrics.frames(ref_batch, rec_batch), strict=True):
                            frame_score_cache[keys[i]] = q_row
                    records: list[dict[str, Any]] = [
                        {
                            "frame": i,
                            "pts_us": display[i]["pts_us"],
                            "on_time": bool(display[i]["stage"] and not display[i]["missed"]),
                            "quality": dict(frame_score_cache[keys[i]]),
                        }
                        for i in range(len(display))
                    ]
                    displayed_hwc.clear()
                    stats = _summarize_display(records)
                    stats.update(_qoe_metrics(report, display, len(display)))
                    diag = diagnostic_telemetry(report, display, trace_mean_mbps=_trace_mean_mbps(trace))
                    q_fid = swift_vod_qoe(stats, quality_metric="psnr")
                    q_perc = swift_vod_qoe(stats, quality_metric="perceptual", calibration=qoe_cal)
                    rows.append({
                        "method": bname,
                        "video": "ShakeNDry_60s",
                        "trace": tname,
                        "mode": "vod",
                        "swift_qoe_psnr": round(q_fid, 4),
                        "swift_qoe_perceptual": round(q_perc, 4),
                        "mean_psnr_db": round(stats["actual_displayed_quality"]["mean_frame_psnr"], 3),
                        "pooled_psnr_db": round(stats["actual_displayed_quality"]["pooled_psnr"], 3),
                        "ms_ssim": round(stats["actual_displayed_quality"]["ms_ssim"], 4),
                        "lpips": round(stats["actual_displayed_quality"]["lpips"], 4),
                        "dists": round(stats["actual_displayed_quality"]["dists"], 4),
                        "playback_fps": round(stats["playback_fps"], 2),
                        "rebuffer_ratio": round(stats["rebuffer_ratio"], 4),
                        "stall_s": round(stats["stall_seconds"], 3),
                        "actual_sent_mbps": round(float(diag["actual_sent_mbps"]), 3),
                        "bandwidth_utilization": round(float(diag["bandwidth_utilization"] or 0.0), 4),
                        "wasted_bytes_ratio": round(float(diag["wasted_bytes_ratio"]), 4),
                        "upgraded_segments": 0,
                    })
            finally:
                decoder.close()

    grp = _summarize_group(rows, "swift_qoe_psnr")
    write_csv(track_b_csv, rows)
    doc = {"panel": str(panel_path), "duration_s": 60.0, "segment_s": 5.0, "summary": grp}
    write_json(Path("artifacts/scale_eval/swift_track_b_summary.json"), doc)
    return doc


def _stage_eval_all(args: argparse.Namespace, *, reuse_cached_pht: bool = False) -> None:
    ckpt_root = args.restored_ckpts
    metrics = QualityMetrics(args.device, perceptual=True, batch_size=4)
    ladders_root = Path("artifacts/paper_v2/ladders")
    ladders_by_video: dict[str, dict[int, list[SegmentManifest]]] = {}
    for vname in UVG7_NAMES:
        video = read_prepared(Path("artifacts/data/uvg") / vname)
        ladders_by_video[vname] = build_swift_restored_vod_ladders(
            video, ckpt_root, ladders_root / vname, metrics,
            vcii_steps=args.vcii_steps, icodec_steps=args.icodec_steps,
            segment_frame_list=(60, 150), device=args.device,
        )

    qoe_cal = json.loads(Path("artifacts/scale_eval/streaming/cal_pht_hts_protected/qoe_calibration.json").read_bytes())
    track_a_dir = Path("artifacts/scale_eval/streaming/swift_restored_track_a")
    track_a = _run_track_a(ladders_by_video, qoe_cal, track_a_dir)
    track_b = _run_track_b(args, ladders_by_video, qoe_cal, reuse_cached_pht=reuse_cached_pht)
    write_json(track_a_dir / "track_a_summary.json", track_a)
    print("TRACK_A_DONE:", json.dumps(track_a, indent=2), flush=True)
    print("TRACK_B_DONE:", json.dumps(track_b["summary"]["methods"], indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train-codec", "eval-all", "eval-abr"), required=True)
    parser.add_argument("--restored-ckpts", type=Path, default=Path("artifacts/weights/swift_restored"))
    parser.add_argument("--train-roots", type=Path, nargs="+", default=None)
    parser.add_argument("--vcii-steps", type=int, default=25_000)
    parser.add_argument("--icodec-steps", type=int, default=30_000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    _seed(272026)
    if args.stage == "train-codec":
        _stage_train_codec(args)
    elif args.stage == "eval-abr":
        _stage_eval_all(args, reuse_cached_pht=True)
    else:
        _stage_eval_all(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
