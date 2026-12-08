"""Phase 3 Gate G3 mechanism pilot: same-backbone C2/C3/C4/C6/C7 across M0-M3 and Swift traces."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import encode_video, encode_video_ladder
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display
from adaptivetokstream.media import read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.profiling import freeze_prior, profile_codec, write_csv
from adaptivetokstream.simulator import Simulation, configured_trace, make_hello, scheduler_for
from benchmarks.portable_statistics import QUALITY, WEIGHTS, display_qoe
from benchmarks.replay_batch import warm_live


def _score_timeline(source: Any, rendered: list[np.ndarray], metrics: QualityMetrics) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    batch = max(1, metrics.batch_size)
    for start in range(0, len(rendered), batch):
        end = min(len(rendered), start + batch)
        quality = metrics.frames(source.frames[start:end], np.stack(rendered[start:end]))
        records.extend({"frame": i, "pts_us": source.pts_us[i], "quality": row}
                       for i, row in enumerate(quality, start))
    return records


def _freeze_train_calibration(
    backend: Any,
    cal_root: Path,
    videos: list[str],
    output: Path,
    *,
    device: str,
) -> tuple[Path, Path]:
    prior_path = output / "stage-prior.json"
    qoe_path = output / "qoe_calibration.json"
    if prior_path.exists() and qoe_path.exists():
        return prior_path, qoe_path
    profiles: list[dict[str, Any]] = []
    qps = backend.capabilities.qp_candidates or (None,)
    for name in videos:
        video = read_prepared(cal_root / name)
        for qp in qps:
            tag = f"qp{qp}" if qp is not None else "native_budget"
            base = output / "calibration" / name / tag
            asset = encode_video(video, backend, base / "asset", qp=qp, gop_frames=129,
                                 effective={"backend": backend.identity.backend, "variant": backend.identity.variant})
            profiles.append(profile_codec(asset, video, backend, base / "rd", device=device, perceptual=True))
    prior_path = output / "stage-prior.json"
    freeze_prior(profiles, prior_path)

    obs = np.array([[float(r[k]) for k in QUALITY] for p in profiles for r in p["rows"] if all(k in r for k in QUALITY)])
    ranges = np.percentile(obs, [10, 90], axis=0).T
    qoe_path = output / "qoe_calibration.json"
    write_json(qoe_path, {
        "cohort": "train",
        "videos": videos,
        "observations": len(obs),
        "normalization": "unclipped Train P10-P90",
        "ranges": dict(zip(QUALITY, ranges.tolist())),
        "weights": WEIGHTS,
        "validation_inputs": 0,
    })
    return prior_path, qoe_path


def _run_condition(
    cfg: Config,
    backend: Any,
    source: Any,
    metrics: QualityMetrics,
    qoe_cal: dict[str, Any],
    *,
    policy: str,
    trace_path: Path,
    prior_path: Path,
    asset: Any,
    asset_ladder: Any = None,
    encoder: Any = None,
    decoder: Any = None,
    mode: str,
    delay_ms: int,
    out_dir: Path,
) -> dict[str, Any]:
    opts = replace(
        cfg,
        network=replace(cfg.network, trace_path=trace_path),
        streaming=replace(cfg.streaming, mode=mode, policy=policy, delay_ms=delay_ms),
    ).validate()
    hello = make_hello(opts, backend, asset, source, asset_ladder=asset_ladder)
    trace = configured_trace(opts)
    asset_key = (
        asset.metadata["cache_key"] if asset is not None
        else (asset_ladder.cache_key if asset_ladder is not None else None)
    )
    sched = scheduler_for(opts, prior_path, None, hello=hello, asset_key=asset_key)
    rendered: list[np.ndarray] = []

    def _sink(pixels: np.ndarray, _pts_us: int) -> None:
        rendered.append(pixels.transpose(2, 0, 1).copy())

    report = Simulation(opts, hello, backend, sched, trace, asset, source, _sink,
                        encoder=encoder, decoder=decoder, asset_ladder=asset_ladder).run()
    records = _score_timeline(source, rendered, metrics)
    display = report["playback"]
    for row, event in zip(records, display, strict=True):
        row["on_time"] = bool(event["stage"] and not event["missed"])
    stats = _summarize_display(records)
    stats.update(_qoe_metrics(report, display, len(display)))
    qoe = display_qoe(stats, qoe_cal, qoe_cal["weights"])
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", {**stats, "qoe": qoe, "sender": report["sender"]})
    dq = stats["actual_displayed_quality"]
    return {
        "mode": mode,
        "trace": trace_path.stem,
        "policy": policy,
        "qoe": round(qoe, 4),
        "psnr_db": round(dq["pooled_psnr"], 3),
        "ms_ssim": round(dq.get("ms_ssim", float("nan")), 4),
        "lpips": round(dq.get("lpips", float("nan")), 4),
        "dists": round(dq.get("dists", float("nan")), 4),
        "playback_fps": round(stats["playback_fps"], 2),
        "miss_rate": round(stats["deadline_miss_rate"], 4),
        "freeze_ratio": round(stats["freeze_ratio"], 4),
        "stall_s": round(stats["stall_seconds"], 3),
        "latency_p95_ms": round(stats["latency_ms_p95"], 1),
        "forward_bytes": int(report["sender"]["forward_application_bytes"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sf_adaptok", "pht_ld", "pht_hts"), required=True)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cal-root", type=Path, default=Path("artifacts/data/calibration"))
    parser.add_argument("--video", type=Path, default=Path("artifacts/data/long/soapbox"))
    parser.add_argument("--panel-dir", type=Path, default=Path("artifacts/paper/panel"))
    parser.add_argument("--mode", choices=("live", "vod"), default="live")
    parser.add_argument("--delay-ms", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _seed(272026)
    codec_cfg = BackendConfig(args.backend, variant=args.variant, layers=args.layers,
                              checkpoint=args.checkpoint, device="cuda:0")
    backend = build_backend(codec_cfg)
    cal_videos = ["car-turn", "surf", "train", "mallard-fly"]
    prior_path, qoe_path = _freeze_train_calibration(
        backend, args.cal_root, cal_videos, args.output, device="cuda:0",
    )
    qoe_cal = json.loads(qoe_path.read_bytes())

    source = read_prepared(args.video)
    panel = json.loads((args.panel_dir / "panel_manifest.json").read_bytes())
    trace_paths = [
        Path(p["path"]) for p in panel["controlled_probes"]
        if p["name"].endswith("_drop75") or p["name"].endswith("_drop90")
    ]
    # Add 2 representative real Swift traces (low-mid & volatile)
    for item in (panel["formal_20_traces"][0], panel["formal_20_traces"][10]):
        trace_paths.append(Path(item["path"]))

    if args.mode == "vod":
        policies = (
            ["full_only", "atomic_stage", "no_deadline", "prefix_only", "vod_waterfill"]
            if not backend.capabilities.supports_qp
            else ["full_only", "atomic_stage", "no_deadline", "joint", "deadline_mpc", "vod_waterfill"]
        )
    else:
        policies = (
            ["full_only", "atomic_stage", "no_deadline", "prefix_only"]
            if not backend.capabilities.supports_qp
            else ["full_only", "atomic_stage", "no_deadline", "joint", "deadline_mpc"]
        )
    cfg = Config(
        codec=codec_cfg,
        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(mode=args.mode, delay_ms=args.delay_ms, shared_gpu=False),
        seed=272026,
    )
    asset = None
    asset_ladder = None
    if args.mode == "vod":
        eff = {"backend": args.backend, "variant": args.variant}
        if backend.capabilities.supports_qp:
            asset_ladder = encode_video_ladder(
                source, backend, args.output / "pilot_asset_ladder", gop_frames=65, effective=eff,
            )
        else:
            asset = encode_video(
                source, backend, args.output / "pilot_asset", qp=None, gop_frames=129, effective=eff,
            )
    encoder = None if args.mode == "vod" else backend.create_encoder()
    decoder = backend.create_decoder(isolated=args.mode == "live" and backend.capabilities.isolate_native_peers)
    if encoder is not None:
        warm_live(backend, read_prepared(args.cal_root / cal_videos[0]), encoder, decoder)
    metrics = QualityMetrics("cuda:0", perceptual=True)
    rows: list[dict[str, Any]] = []
    try:
        for trace_path in trace_paths:
            for policy in policies:
                row = _run_condition(
                    cfg, backend, source, metrics, qoe_cal,
                    policy=policy, trace_path=trace_path, prior_path=prior_path,
                    asset=asset, asset_ladder=asset_ladder, encoder=encoder, decoder=decoder,
                    mode=args.mode, delay_ms=args.delay_ms,
                    out_dir=args.output / "runs" / trace_path.stem / policy,
                )
                rows.append(row)
                print(
                    f"[pilot] {trace_path.stem:22s} {policy:12s} | QoE={row['qoe']:+.4f} "
                    f"PSNR={row['psnr_db']:.2f} LPIPS={row['lpips']:.3f} "
                    f"FPS={row['playback_fps']:.1f} miss={row['miss_rate']:.3f} bytes={row['forward_bytes']}",
                    flush=True,
                )
    finally:
        decoder.close()
        if encoder is not None:
            encoder.close()

    write_csv(args.output / "pilot_summary.csv", rows)
    prog_policies = ("prefix_only",) if not backend.capabilities.supports_qp else ("joint", "deadline_mpc")
    by_key = {(r["trace"], r["policy"]): r for r in rows}
    traces_seen = sorted({r["trace"] for r in rows})
    deltas = {}
    for prog_policy in prog_policies:
        for ctrl in ("full_only", "atomic_stage", "no_deadline"):
            diffs = [by_key[t, prog_policy]["qoe"] - by_key[t, ctrl]["qoe"] for t in traces_seen]
            deltas[f"{prog_policy}_minus_{ctrl}"] = {
                "mean_qoe_delta": round(float(np.mean(diffs)), 4),
                "win_fraction": round(float(np.mean([d > 0 for d in diffs])), 4),
                "per_trace": {t: round(d, 4) for t, d in zip(traces_seen, diffs, strict=True)},
            }
    verdict = {
        "backend": args.backend,
        "variant": args.variant,
        "mode": args.mode,
        "delay_ms": args.delay_ms,
        "video": args.video.name,
        "traces": len(traces_seen),
        "deltas": deltas,
    }
    write_json(args.output / "pilot_verdict.json", verdict)
    print("PILOT VERDICT:", json.dumps(verdict, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
