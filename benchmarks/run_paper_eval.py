"""Phase 4 ATS-UE formal evaluation runner across frozen 20-trace Swift panel and M0-M3 probes."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display
from adaptivetokstream.media import read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import write_csv
from adaptivetokstream.simulator import Simulation, configured_trace, make_hello, scheduler_for
from benchmarks.baselines.abr import simulate_vod_abr
from benchmarks.baselines.hevc import AV1_SVC_ANNOTATION, build_vod_ladder, run_hevc_ll
from benchmarks.pilot_mechanism import _freeze_train_calibration, _score_timeline
from benchmarks.portable_statistics import display_qoe
from benchmarks.replay_batch import warm_live


def _load_traces(panel_dir: Path, trace_set: str) -> list[tuple[str, Path]]:
    panel = json.loads((panel_dir / "panel_manifest.json").read_bytes())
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


def _paired_bootstrap(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 272026) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_delta": round(float(diff.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "win_rate": round(float(np.mean(diff > 0)), 4),
        "n_pairs": len(diff),
    }


def _run_external_vod(
    videos: list[Path],
    traces: list[tuple[str, Path]],
    qoe_cal: dict[str, Any],
    output: Path,
    device: str,
) -> list[dict[str, Any]]:
    metrics = QualityMetrics(device, perceptual=True)
    rows: list[dict[str, Any]] = []
    for vpath in videos:
        video = read_prepared(vpath)
        hevc_segs = build_vod_ladder(video, output / "ladders" / vpath.name, metrics, family="hevc")
        av1_segs = build_vod_ladder(video, output / "ladders" / vpath.name, metrics, family="av1_svc")
        configs = [
            ("B1_bola_x265", "bola", hevc_segs, False, "libx265 VOD ladder"),
            ("B2_pensieve_mpc_x265", "pensieve_mpc", hevc_segs, False, "libx265 VOD ladder"),
            ("B3_bola_fs_x265", "bola_fs", hevc_segs, False, "libx265 VOD ladder"),
            ("B4_grad_av1_svc", "grad", av1_segs, True, AV1_SVC_ANNOTATION),
        ]
        for tname, tpath in traces:
            trace = BandwidthTrace.from_swift(tpath, Path("third_party/swift"))
            for method, strategy, segs, layered, note in configs:
                res = simulate_vod_abr(segs, trace, strategy=strategy, layered_delta=layered)
                qoe = display_qoe(res, qoe_cal, qoe_cal["weights"])
                dq = res["actual_displayed_quality"]
                rows.append({
                    "method": method,
                    "video": vpath.name,
                    "trace": tname,
                    "mode": "vod",
                    "qoe": round(qoe, 4),
                    "psnr_db": round(dq["pooled_psnr"], 3),
                    "ms_ssim": round(dq["ms_ssim"], 4),
                    "lpips": round(dq["lpips"], 4),
                    "dists": round(dq["dists"], 4),
                    "playback_fps": round(res["playback_fps"], 2),
                    "miss_rate": 0.0,
                    "freeze_ratio": round(res["freeze_ratio"], 4),
                    "stall_s": round(res["stall_seconds"], 3),
                    "forward_bytes": int(res["forward_bytes"]),
                    "annotation": note,
                })
    write_csv(output / "external_vod_summary.csv", rows)
    _write_method_aggregate(rows, output / "external_vod_aggregate.json")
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
    codec_cfg = BackendConfig(args.backend, variant=args.variant, layers=args.layers,
                              checkpoint=args.checkpoint, device=args.device)
    backend = build_backend(codec_cfg)
    cal_videos = ["car-turn", "surf", "train", "mallard-fly"]
    prior_path, qoe_path = _freeze_train_calibration(
        backend, args.cal_root, cal_videos, args.output, device=args.device,
    )
    qoe_cal = json.loads((args.qoe_cal or qoe_path).read_bytes())
    policies = args.policies or (
        ["full_only", "atomic_stage", "prefix_only"]
        if not backend.capabilities.supports_qp
        else (["qp_only"] if backend.capabilities.layers == 1 else ["full_only", "atomic_stage", "deadline_mpc"])
    )
    base_cfg = Config(
        codec=codec_cfg,
        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(mode=args.mode, delay_ms=args.delay_ms, shared_gpu=False),
        seed=272026,
    )
    metrics = QualityMetrics(args.device, perceptual=True)
    encoder = None if args.mode == "vod" else backend.create_encoder()
    decoder = backend.create_decoder(isolated=args.mode == "live" and backend.capabilities.isolate_native_peers)
    if encoder is not None:
        warm_live(backend, read_prepared(args.cal_root / cal_videos[0]), encoder, decoder)

    rows: list[dict[str, Any]] = []
    try:
        for vpath in videos:
            source = read_prepared(vpath)
            asset = (
                encode_video(source, backend, args.output / "assets" / vpath.name,
                             qp=(args.vod_qp if args.vod_qp is not None else backend.capabilities.default_qp),
                             gop_frames=129,
                             effective={"backend": args.backend, "variant": args.variant})
                if args.mode == "vod" else None
            )
            for tname, tpath in traces:
                for policy in policies:
                    run_dir = args.output / "runs" / vpath.name / tname / policy
                    summary_file = run_dir / "summary.json"
                    if summary_file.exists():
                        row = json.loads(summary_file.read_bytes())["row"]
                        rows.append(row)
                        continue
                    opts = replace(
                        base_cfg,
                        network=replace(base_cfg.network, trace_path=tpath),
                        streaming=replace(base_cfg.streaming, policy=policy),
                    ).validate()
                    hello = make_hello(opts, backend, asset, source)
                    trace = configured_trace(opts)
                    sched = scheduler_for(opts, prior_path, None, hello=hello,
                                          asset_key=asset.metadata["cache_key"] if asset is not None else None)
                    rendered: list[np.ndarray] = []

                    def _sink(pixels: np.ndarray, _pts_us: int, buf: list[np.ndarray] = rendered) -> None:
                        buf.append(pixels.transpose(2, 0, 1).copy())

                    report = Simulation(opts, hello, backend, sched, trace, asset, source, _sink,
                                        encoder=encoder, decoder=decoder).run()
                    records = _score_timeline(source, rendered, metrics)
                    display = report["playback"]
                    for rec, event in zip(records, display, strict=True):
                        rec["on_time"] = bool(event["stage"] and not event["missed"])
                    stats = _summarize_display(records)
                    stats.update(_qoe_metrics(report, display, len(display)))
                    qoe = display_qoe(stats, qoe_cal, qoe_cal["weights"])
                    dq = stats["actual_displayed_quality"]
                    row = {
                        "method": f"{args.backend}:{policy}",
                        "backend": args.backend,
                        "variant": args.variant or "",
                        "policy": policy,
                        "video": vpath.name,
                        "trace": tname,
                        "mode": args.mode,
                        "qoe": round(qoe, 4),
                        "psnr_db": round(dq["pooled_psnr"], 3),
                        "ms_ssim": round(dq.get("ms_ssim", float("nan")), 4),
                        "lpips": round(dq.get("lpips", float("nan")), 4),
                        "dists": round(dq.get("dists", float("nan")), 4),
                        "playback_fps": round(stats["playback_fps"], 2),
                        "miss_rate": round(stats["deadline_miss_rate"], 4),
                        "freeze_ratio": round(stats["freeze_ratio"], 4),
                        "stall_s": round(stats["stall_seconds"], 3),
                        "forward_bytes": int(report["sender"]["forward_application_bytes"]),
                    }
                    run_dir.mkdir(parents=True, exist_ok=True)
                    write_json(summary_file, {"row": row, "stats": stats, "sender": report["sender"]})
                    rows.append(row)
                    print(
                        f"[paper] {vpath.name:14s} {tname:22s} {policy:12s} | "
                        f"QoE={row['qoe']:+.4f} PSNR={row['psnr_db']:.2f} "
                        f"FPS={row['playback_fps']:.1f} miss={row['miss_rate']:.3f}",
                        flush=True,
                    )
    finally:
        decoder.close()
        if encoder is not None:
            encoder.close()

    write_csv(args.output / "summary.csv", rows)
    _write_method_aggregate(rows, args.output / "aggregate.json")
    return rows


def _write_method_aggregate(rows: list[dict[str, Any]], out_path: Path) -> None:
    methods = sorted({r["method"] for r in rows})
    summary: dict[str, Any] = {"methods": {}, "paired_vs_first": {}}
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        summary["methods"][m] = {
            "runs": len(sub),
            "qoe_mean": round(float(np.mean([r["qoe"] for r in sub])), 4),
            "qoe_median": round(float(np.median([r["qoe"] for r in sub])), 4),
            "psnr_mean": round(float(np.mean([r["psnr_db"] for r in sub])), 3),
            "ms_ssim_mean": round(float(np.mean([r["ms_ssim"] for r in sub])), 4),
            "lpips_mean": round(float(np.mean([r["lpips"] for r in sub])), 4),
            "fps_mean": round(float(np.mean([r["playback_fps"] for r in sub])), 2),
            "miss_mean": round(float(np.mean([r["miss_rate"] for r in sub])), 4),
            "stall_mean_s": round(float(np.mean([r["stall_s"] for r in sub])), 3),
        }
    if len(methods) >= 2:
        by_key = {(r["method"], r["video"], r["trace"]): r["qoe"] for r in rows}
        pairs = sorted({(r["video"], r["trace"]) for r in rows})
        ref = methods[0]
        for other in methods[1:]:
            a = [by_key[other, v, t] for v, t in pairs if (other, v, t) in by_key and (ref, v, t) in by_key]
            b = [by_key[ref, v, t] for v, t in pairs if (other, v, t) in by_key and (ref, v, t) in by_key]
            if a:
                summary["paired_vs_first"][f"{other}_minus_{ref}"] = _paired_bootstrap(a, b)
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
    parser.add_argument("--mode", choices=("live", "vod"), default="live")
    parser.add_argument("--vod-qp", type=int, default=None)
    parser.add_argument("--delay-ms", type=int, default=500)
    parser.add_argument("--trace-set", choices=("swift20", "probes", "all"), default="swift20")
    parser.add_argument("--videos", type=Path, nargs="+", default=[
        Path("artifacts/data/long/soapbox"),
        Path("artifacts/data/long/dance-twirl"),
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
        assert args.qoe_cal is not None, "--qoe-cal required for external_vod"
        qoe_cal = json.loads(args.qoe_cal.read_bytes())
        _run_external_vod(args.videos, traces, qoe_cal, args.output, args.device)
    elif args.suite == "hevc_ll":
        _run_hevc_ll(args.videos, args.output, args.device)
    else:
        _run_neural_suite(args, args.videos, traces)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
