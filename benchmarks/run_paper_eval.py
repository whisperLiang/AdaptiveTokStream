"""Unified formal evaluation runner with cryptographic cache verification, dual QoE, and Crossed Bootstrap."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video, encode_video_ladder
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display, diagnostic_telemetry
from adaptivetokstream.media import read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from adaptivetokstream.simulator import Simulation, configured_trace, make_hello, scheduler_for
from benchmarks.baselines.abr import simulate_vod_abr
from benchmarks.baselines.hevc import build_vod_ladder, run_hevc_ll
from benchmarks.baselines.shvc import build_shvc_vod_ladder
from benchmarks.pilot_mechanism import _freeze_train_calibration, _score_timeline
from benchmarks.portable_statistics import crossed_bootstrap, live_display_qoe, swift_vod_qoe
from benchmarks.replay_batch import warm_live

EVAL_SCHEMA_VERSION = "ats-eval-v2-unified"


def _git_fingerprint() -> str:
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "diff", "--", "src/", "benchmarks/"], text=True)
        return hashlib.sha256(f"{head}\n{diff}".encode()).hexdigest()[:16]
    except Exception:
        return "unknown"


def _cache_signature(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _trace_mean_mbps(trace: BandwidthTrace) -> float:
    return float(np.mean(trace.mbps)) if len(trace.mbps) else 0.0


def _load_traces(panel_dir: Path, trace_set: str) -> list[tuple[str, Path]]:
    panel = json.loads((panel_dir / "panel_manifest.json").read_bytes())
    if trace_set in panel:
        return [(item["name"], Path(item["path"])) for item in panel[trace_set]]
    if trace_set == "swift20":
        return [(item["name"], Path(item["path"])) for item in panel["formal_20_traces"]]
    if trace_set == "probes":
        return [(item["name"], Path(item["path"])) for item in panel["controlled_probes"]]
    if trace_set == "all":
        return (
            [(item["name"], Path(item["path"])) for item in panel["formal_20_traces"]]
            + [(item["name"], Path(item["path"])) for item in panel["controlled_probes"]]
        )
    raise ValueError(f"unsupported trace set: {trace_set}")


def _run_external_vod(
    videos: list[Path],
    traces: list[tuple[str, Path]],
    qoe_cal: dict[str, Any] | None,
    output: Path,
    device: str,
    *,
    hevc_family: str = "hevc_swift5",
    segment_frames: int = 150,
    buffer_max_s: float = 30.0,
    init_buffer_s: float = 2.0,
    ladder_cache: Path | None = None,
    include_shvc: bool = False,
    shvc_segment_frames: int = 32,
) -> list[dict[str, Any]]:
    batch_sz = 4 if str(device).startswith("cuda") else 2
    metrics = QualityMetrics(device, perceptual=True, batch_size=batch_sz)
    cache_root = ladder_cache or (output / "ladders")
    rows: list[dict[str, Any]] = []
    for vpath in videos:
        video = read_prepared(vpath)
        hevc_segs = build_vod_ladder(
            video, cache_root / vpath.name, metrics,
            family=hevc_family, segment_frames=segment_frames,
        )
        configs = [
            (f"B1_bola_{hevc_family}", "bola", hevc_segs, False),
            (f"B2_robust_mpc_{hevc_family}", "robust_mpc", hevc_segs, False),
            (f"B3_bola_fs_{hevc_family}", "bola_fs", hevc_segs, False),
        ]
        if include_shvc:
            shvc_segs = build_shvc_vod_ladder(
                video, cache_root / vpath.name, metrics, segment_frames=shvc_segment_frames,
            )
            configs.append(("B4_grad_shvc_authentic", "grad", shvc_segs, True))
        for tname, tpath in traces:
            trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
            t_mean = _trace_mean_mbps(trace)
            for method, strategy, segs, layered in configs:
                res = simulate_vod_abr(
                    segs, trace, strategy=strategy, layered_delta=layered,
                    buffer_max_s=buffer_max_s, init_buffer_s=init_buffer_s,
                    trace_mean_mbps=t_mean,
                )
                q_fid = swift_vod_qoe(res, quality_metric="psnr")
                q_perc = swift_vod_qoe(res, quality_metric="perceptual", calibration=qoe_cal)
                dq = res["actual_displayed_quality"]
                rows.append({
                    "method": method,
                    "video": vpath.name,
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
                    "forward_bytes": int(res["forward_bytes"]),
                })
    write_csv(output / "external_vod_summary.csv", rows)
    _write_method_aggregate(rows, output / "external_vod_aggregate.json", primary_metric="swift_qoe_psnr")
    return rows


def _run_hevc_ll(videos: list[Path], output: Path, device: str) -> list[dict[str, Any]]:
    metrics = QualityMetrics(device, perceptual=True)
    rows: list[dict[str, Any]] = []
    for vpath in videos:
        video = read_prepared(vpath)
        for kbps in (1000, 2000, 4000, 8000):
            res = run_hevc_ll(video, kbps, metrics, use_nvenc=False)
            dq = res["actual_displayed_quality"]
            rows.append({
                "method": "B6_hevc_ll",
                "video": vpath.name,
                "target_kbps": kbps,
                "achieved_kbps": round(res["achieved_kbps"], 1),
                "psnr_db": round(dq["pooled_psnr"], 3),
                "ms_ssim": round(dq["ms_ssim"], 4),
                "lpips": round(dq["lpips"], 4),
                "dists": round(dq["dists"], 4),
                "forward_bytes": int(res["forward_bytes"]),
            })
    write_csv(output / "hevc_ll_summary.csv", rows)
    return rows


def _run_neural_suite(
    args: argparse.Namespace,
    videos: list[Path],
    traces: list[tuple[str, Path]],
) -> list[dict[str, Any]]:
    codec_cfg = BackendConfig(
        args.backend, variant=args.variant, layers=args.layers,
        checkpoint=args.checkpoint, device=args.device,
    )
    backend = build_backend(codec_cfg)
    cal_videos = ["car-turn", "surf", "train", "mallard-fly"]
    prior_path, qoe_path = _freeze_train_calibration(
        backend, args.cal_root, cal_videos, args.output, device=args.device,
    )
    qoe_cal_path = args.qoe_cal or qoe_path
    qoe_cal = json.loads(qoe_cal_path.read_bytes())
    prior_sha = sha256(prior_path)
    qoe_sha = sha256(qoe_cal_path)
    git_fp = _git_fingerprint()

    if args.policies:
        policies = args.policies
    elif args.mode == "vod":
        policies = ["full_only", "vod_waterfill"]
    else:
        policies = (
            ["full_only", "atomic_stage", "prefix_only"]
            if not backend.capabilities.supports_qp
            else (["qp_only"] if backend.capabilities.layers == 1 else ["full_only", "atomic_stage", "deadline_mpc"])
        )

    delay_ms = args.delay_ms if args.delay_ms is not None else (2000 if args.mode == "vod" else 500)
    buffer_max_s = args.buffer_max_s if args.buffer_max_s is not None else (16.0 if args.mode == "vod" else None)

    base_cfg = Config(
        codec=codec_cfg,
        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(
            mode=args.mode,
            delay_ms=delay_ms,
            buffer_max_s=buffer_max_s,
            vod_safe_buffer_s=args.vod_safe_buffer_s,
            horizon_ms=(4000 if args.mode == "vod" else 500),
            shared_gpu=False,
        ),
        seed=272026,
    )
    batch_sz = 4 if str(args.device).startswith("cuda") else 2
    metrics = QualityMetrics(args.device, perceptual=True, batch_size=batch_sz)
    encoder = None if args.mode == "vod" else backend.create_encoder()
    decoder = backend.create_decoder(isolated=args.mode == "live" and backend.capabilities.isolate_native_peers)
    if getattr(backend, "fast_decode", False) and hasattr(decoder, "enable_fast_decode"):
        cal0 = read_prepared(args.cal_root / cal_videos[0])
        decoder.enable_fast_decode(warmup_hw=(cal0.height, cal0.width))
    if encoder is not None:
        warm_live(backend, read_prepared(args.cal_root / cal_videos[0]), encoder, decoder)

    assets_root = args.assets_cache or (args.output / "assets")
    rows: list[dict[str, Any]] = []
    try:
        for vpath in videos:
            source = read_prepared(vpath)
            if getattr(backend, "fast_decode", False) and hasattr(decoder, "enable_fast_decode"):
                decoder.enable_fast_decode(warmup_hw=(source.height, source.width))
            asset = None
            asset_ladder = None
            if args.mode == "vod":
                use_ladder = args.vod_qp is None and backend.capabilities.supports_qp
                if use_ladder:
                    vod_gop = args.vod_gop_frames if args.vod_gop_frames is not None else 65
                    asset_ladder = encode_video_ladder(
                        source, backend, assets_root / vpath.name / f"multi_qp_gop{vod_gop}",
                        gop_frames=vod_gop,
                        effective={"backend": args.backend, "variant": args.variant},
                    )
                else:
                    vod_gop = args.vod_gop_frames if args.vod_gop_frames is not None else 129
                    qp_val = args.vod_qp if args.vod_qp is not None else backend.capabilities.default_qp
                    qp_tag = f"qp{qp_val}" if qp_val is not None else "native"
                    asset = encode_video(
                        source, backend, assets_root / vpath.name / qp_tag,
                        qp=qp_val, gop_frames=vod_gop,
                        effective={"backend": args.backend, "variant": args.variant},
                    )
            asset_key = (
                asset.metadata["cache_key"] if asset is not None
                else (asset_ladder.cache_key if asset_ladder is not None else None)
            )
            for tname, tpath in traces:
                trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
                t_mean = _trace_mean_mbps(trace)
                for policy in policies:
                    run_dir = args.output / "runs" / vpath.name / tname / policy
                    summary_file = run_dir / "summary.json"
                    opts = replace(
                        base_cfg,
                        network=replace(base_cfg.network, trace_path=tpath),
                        streaming=replace(base_cfg.streaming, policy=policy),
                    ).validate()
                    sig = _cache_signature({
                        "schema": EVAL_SCHEMA_VERSION,
                        "git": git_fp,
                        "codec": backend.identity.bitstream_config,
                        "weights": list(backend.identity.weights_sha256),
                        "video_sha": source.metadata["frames_sha256"],
                        "asset_key": asset_key,
                        "trace": tname,
                        "config": opts.to_dict(),
                        "prior_sha": prior_sha,
                        "qoe_sha": qoe_sha,
                    })
                    if summary_file.exists():
                        cached = json.loads(summary_file.read_bytes())
                        if cached.get("cache_signature") == sig:
                            rows.append(cached["row"])
                            continue

                    hello = make_hello(opts, backend, asset, source, asset_ladder=asset_ladder)
                    sched = scheduler_for(
                        opts, prior_path, None, hello=hello, asset_key=asset_key,
                    )
                    rendered: list[np.ndarray] = []

                    def _sink(pixels: np.ndarray, _pts_us: int, buf: list[np.ndarray] = rendered) -> None:
                        buf.append(pixels.transpose(2, 0, 1).copy())

                    report = Simulation(
                        opts, hello, backend, sched, trace, asset, source, _sink,
                        encoder=encoder, decoder=decoder, asset_ladder=asset_ladder,
                    ).run()
                    records = _score_timeline(source, rendered, metrics)
                    display = report["playback"]
                    for rec, event in zip(records, display, strict=True):
                        rec["on_time"] = bool(event["stage"] and not event["missed"])
                    stats = _summarize_display(records)
                    stats.update(_qoe_metrics(report, display, len(display)))
                    tele = diagnostic_telemetry(report, display, trace_mean_mbps=t_mean)
                    stats.update(tele)
                    selected_qps = [
                        int(e["qp"]) for e in report["sender_events"]
                        if e["kind"] == "VOD_GOP_QP_SELECTED"
                    ]
                    if selected_qps:
                        stats["selected_qps"] = selected_qps

                    q_fid = swift_vod_qoe(stats, quality_metric="psnr")
                    q_perc = swift_vod_qoe(stats, quality_metric="perceptual", calibration=qoe_cal)
                    q_live = live_display_qoe(stats, qoe_cal, target_sla_ms=float(delay_ms))
                    dq = stats["actual_displayed_quality"]
                    row = {
                        "method": f"{args.backend}:{policy}",
                        "backend": args.backend,
                        "variant": args.variant or "",
                        "policy": policy,
                        "video": vpath.name,
                        "trace": tname,
                        "mode": args.mode,
                        "swift_qoe_psnr": round(q_fid, 4),
                        "swift_qoe_perceptual": round(q_perc, 4),
                        "live_qoe": round(q_live, 4),
                        "mean_psnr_db": round(dq.get("mean_frame_psnr", dq["pooled_psnr"]), 3),
                        "pooled_psnr_db": round(dq["pooled_psnr"], 3),
                        "ms_ssim": round(dq.get("ms_ssim", float("nan")), 4),
                        "lpips": round(dq.get("lpips", float("nan")), 4),
                        "dists": round(dq.get("dists", float("nan")), 4),
                        "playback_fps": round(stats["playback_fps"], 2),
                        "miss_rate": round(stats["deadline_miss_rate"], 4),
                        "rebuffer_ratio": round(stats["rebuffer_ratio"], 4),
                        "freeze_ratio": round(stats["freeze_ratio"], 4),
                        "stall_s": round(stats["stall_seconds"], 3),
                        "actual_sent_mbps": tele["actual_sent_mbps"],
                        "bandwidth_utilization": tele["bandwidth_utilization"],
                        "wasted_bytes_ratio": tele["wasted_bytes_ratio"],
                        "forward_bytes": int(report["sender"]["forward_application_bytes"]),
                    }
                    run_dir.mkdir(parents=True, exist_ok=True)
                    write_json(summary_file, {
                        "cache_signature": sig,
                        "row": row,
                        "stats": stats,
                        "telemetry": tele,
                        "sender": report["sender"],
                    })
                    rows.append(row)
                    print(
                        f"[paper] {vpath.name:14s} {tname:22s} {policy:14s} | "
                        f"SwiftQoE={row['swift_qoe_psnr']:+.2f} LiveQoE={row['live_qoe']:+.3f} "
                        f"PSNR={row['mean_psnr_db']:.2f} sent={row['actual_sent_mbps']:.2f}Mbps "
                        f"waste={row['wasted_bytes_ratio']:.3f}",
                        flush=True,
                    )
    finally:
        decoder.close()
        if encoder is not None:
            encoder.close()

    primary = "swift_qoe_psnr" if args.mode == "vod" else "live_qoe"
    write_csv(args.output / "summary.csv", rows)
    _write_method_aggregate(rows, args.output / "aggregate.json", primary_metric=primary)
    return rows


def _write_method_aggregate(rows: list[dict[str, Any]], out_path: Path, *, primary_metric: str) -> None:
    methods = sorted({r["method"] for r in rows})
    summary: dict[str, Any] = {"primary_metric": primary_metric, "methods": {}, "crossed_vs_first": {}}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        summary["methods"][m] = {
            "runs": len(sub),
            f"{primary_metric}_mean": round(float(np.mean([r[primary_metric] for r in sub])), 4),
            f"{primary_metric}_median": round(float(np.median([r[primary_metric] for r in sub])), 4),
            "mean_psnr_db": round(float(np.mean([r["mean_psnr_db"] for r in sub])), 3),
            "ms_ssim_mean": round(float(np.mean([r["ms_ssim"] for r in sub])), 4),
            "lpips_mean": round(float(np.mean([r["lpips"] for r in sub])), 4),
            "fps_mean": round(float(np.mean([r["playback_fps"] for r in sub])), 2),
            "rebuffer_ratio_mean": round(float(np.mean([r["rebuffer_ratio"] for r in sub])), 4),
            "stall_mean_s": round(float(np.mean([r["stall_s"] for r in sub])), 3),
            "sent_mbps_mean": round(float(np.mean([r["actual_sent_mbps"] for r in sub])), 3),
            "wasted_bytes_ratio_mean": round(float(np.mean([r["wasted_bytes_ratio"] for r in sub])), 4),
        }
    if len(methods) >= 2:
        videos = sorted({r["video"] for r in rows})
        traces = sorted({r["trace"] for r in rows})
        by_key = {(r["method"], r["video"], r["trace"]): r[primary_metric] for r in rows}
        ref = methods[0]
        for other in methods[1:]:
            if len(videos) >= 2 and len(traces) >= 2 and all(
                (other, v, t) in by_key and (ref, v, t) in by_key for v in videos for t in traces
            ):
                deltas = np.array(
                    [[[by_key[other, v, t] - by_key[ref, v, t]] for t in traces] for v in videos],
                    dtype=np.float64,
                )
                summary["crossed_vs_first"][f"{other}_minus_{ref}"] = crossed_bootstrap(deltas)
            else:
                summary["crossed_vs_first"][f"{other}_minus_{ref}"] = {
                    "status": "INSUFFICIENT_AXES",
                    "videos": len(videos),
                    "traces": len(traces),
                }
    write_json(out_path, summary)
    print("AGGREGATE:", json.dumps(summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("external_vod", "hevc_ll", "neural"), required=True)
    parser.add_argument("--backend", default="pht_hts")
    parser.add_argument("--variant", default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--mode", choices=("live", "vod"), default="vod")
    parser.add_argument("--vod-qp", type=int, default=None)
    parser.add_argument("--vod-gop-frames", type=int, default=None)
    parser.add_argument("--delay-ms", type=int, default=None)
    parser.add_argument("--buffer-max-s", type=float, default=None)
    parser.add_argument("--vod-safe-buffer-s", type=float, default=4.0)
    parser.add_argument("--hevc-family", choices=("hevc", "hevc_swift5", "hevc_swift6"), default="hevc_swift5")
    parser.add_argument("--segment-frames", type=int, default=150)
    parser.add_argument("--ladder-cache", type=Path, default=None)
    parser.add_argument("--assets-cache", type=Path, default=None)
    parser.add_argument("--include-shvc", action="store_true")
    parser.add_argument("--shvc-segment-frames", type=int, default=32)
    parser.add_argument("--trace-set", default="swift20")
    parser.add_argument("--videos", type=Path, nargs="+", default=[
        Path("artifacts/data/uvg/ShakeNDry"),
    ])
    parser.add_argument("--cal-root", type=Path, default=Path("artifacts/data/calibration"))
    parser.add_argument("--panel-dir", type=Path, default=Path("artifacts/paper/panel"))
    parser.add_argument("--qoe-cal", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _seed(272026)
    traces = _load_traces(args.panel_dir, args.trace_set)
    if args.suite == "external_vod":
        qoe_cal = json.loads(args.qoe_cal.read_bytes()) if args.qoe_cal else None
        _run_external_vod(
            args.videos, traces, qoe_cal, args.output, args.device,
            hevc_family=args.hevc_family, segment_frames=args.segment_frames,
            buffer_max_s=(args.buffer_max_s or 30.0),
            init_buffer_s=((args.delay_ms or 2000) / 1000.0),
            ladder_cache=args.ladder_cache,
            include_shvc=args.include_shvc,
            shvc_segment_frames=args.shvc_segment_frames,
        )
    elif args.suite == "hevc_ll":
        _run_hevc_ll(args.videos, args.output, args.device)
    else:
        _run_neural_suite(args, args.videos, traces)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
