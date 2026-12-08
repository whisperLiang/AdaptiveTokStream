"""Diagnostic gate suite D1-D6 for verifying codec RD, compute, utilization, Oracle, buffer, and QP coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import VideoAssetLadder, encode_video, encode_video_ladder
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display, diagnostic_telemetry
from adaptivetokstream.media import read_prepared
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.profiling import profile_codec, profile_codec_ladder, write_csv
from adaptivetokstream.simulator import Simulation, make_hello, scheduler_for
from benchmarks.pilot_mechanism import _freeze_train_calibration, _score_timeline
from benchmarks.portable_statistics import swift_vod_qoe


def _run_cbr(
    *,
    backend: Any,
    codec_cfg: BackendConfig,
    source: Any,
    asset: Any,
    asset_ladder: VideoAssetLadder | None = None,
    prior_path: Path,
    rd_path: Path | None,
    metrics: QualityMetrics,
    decoder: Any,
    bandwidth_mbps: float,
    policy: str,
    delay_ms: int = 2000,
    buffer_max_s: float = 16.0,
    vod_safe_buffer_s: float = 4.0,
    rtt_ms: float = 40.0,
) -> dict[str, Any]:
    trace = BandwidthTrace.constant(bandwidth_mbps)
    cfg = Config(
        codec=codec_cfg,
        network=NetworkConfig(bandwidth_mbps=bandwidth_mbps, rtt_ms=rtt_ms, initial_estimate_mbps=min(3.0, bandwidth_mbps)),
        streaming=StreamingConfig(
            mode="vod",
            policy=policy,
            delay_ms=delay_ms,
            buffer_max_s=buffer_max_s,
            vod_safe_buffer_s=vod_safe_buffer_s,
            horizon_ms=4000,
            shared_gpu=False,
        ),
        seed=272026,
    ).validate()
    hello = make_hello(cfg, backend, asset, source, asset_ladder=asset_ladder)
    oracle_fn = (lambda size, start: trace.finish(size, start)) if policy == "oracle" else None
    asset_key = (
        asset.metadata["cache_key"] if asset is not None
        else (asset_ladder.cache_key if asset_ladder is not None else None)
    )
    sched = scheduler_for(
        cfg, prior_path, rd_path, future_service=oracle_fn, hello=hello,
        asset_key=asset_key,
    )
    rendered: list[np.ndarray] = []

    def _sink(pixels: np.ndarray, _pts_us: int, buf: list[np.ndarray] = rendered) -> None:
        buf.append(pixels.transpose(2, 0, 1).copy())

    report = Simulation(cfg, hello, backend, sched, trace, asset, source, _sink,
                        decoder=decoder, asset_ladder=asset_ladder).run()
    records = _score_timeline(source, rendered, metrics)
    display = report["playback"]
    for rec, event in zip(records, display, strict=True):
        rec["on_time"] = bool(event["stage"] and not event["missed"])
    stats = _summarize_display(records)
    stats.update(_qoe_metrics(report, display, len(display)))
    tele = diagnostic_telemetry(report, display, trace_mean_mbps=bandwidth_mbps)
    stats.update(tele)
    dq = stats["actual_displayed_quality"]
    return {
        "policy": policy,
        "bw_mbps": bandwidth_mbps,
        "buffer_max_s": buffer_max_s,
        "swift_qoe_psnr": round(swift_vod_qoe(stats, quality_metric="psnr"), 3),
        "swift_qoe_perc": round(swift_vod_qoe(stats, quality_metric="perceptual"), 4),
        "mean_psnr_db": round(dq.get("mean_frame_psnr", dq["pooled_psnr"]), 3),
        "pooled_psnr_db": round(dq["pooled_psnr"], 3),
        "ms_ssim": round(dq.get("ms_ssim", float("nan")), 4),
        "lpips": round(dq.get("lpips", float("nan")), 4),
        "fps": round(stats["playback_fps"], 2),
        "stall_s": round(stats["stall_seconds"], 3),
        "rebuf_ratio": round(stats["rebuffer_ratio"], 4),
        "frame_drops": int(report["frame_drops"]),
        "sent_mbps": tele["actual_sent_mbps"],
        "bw_util": tele["bandwidth_utilization"],
        "base_ratio": tele["base_ref_bytes_ratio"],
        "enh_ratio": tele["enhancement_bytes_ratio"],
        "waste_ratio": tele["wasted_bytes_ratio"],
        "dec_queue_p95_ms": tele["gpu_decode_queue_ms_p95"],
        "stages": json.dumps(tele["displayed_stage_histogram"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--video", type=Path, default=Path("artifacts/data/uvg/ShakeNDry"))
    parser.add_argument("--cal-root", type=Path, default=Path("artifacts/data/calibration"))
    parser.add_argument("--qp", type=int, default=None)
    parser.add_argument("--scan-qps", type=int, nargs="*", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _seed(272026)
    args.output.mkdir(parents=True, exist_ok=True)
    codec_cfg = BackendConfig(
        args.backend, variant=args.variant, layers=args.layers,
        checkpoint=args.checkpoint, device=args.device,
    )
    backend = build_backend(codec_cfg)
    cal_videos = ["car-turn", "surf", "train", "mallard-fly"]
    prior_path, _ = _freeze_train_calibration(
        backend, args.cal_root, cal_videos, args.output / "calibration", device=args.device,
    )

    source = read_prepared(args.video)
    metrics = QualityMetrics(args.device, perceptual=True)

    # D1 & D6: Static RD + QP x Prefix scan
    qps = args.scan_qps if args.scan_qps else ([args.qp] if args.qp is not None else (list(backend.capabilities.qp_candidates) or [None]))
    use_ladder = args.qp is None and backend.capabilities.supports_qp
    d1_rows: list[dict[str, Any]] = []
    primary_asset = None
    primary_ladder: VideoAssetLadder | None = None
    primary_rd_path = None
    if use_ladder:
        primary_ladder = encode_video_ladder(
            source, backend, args.output / "assets" / "multi_qp_gop65",
            qps=qps, gop_frames=65, effective={"backend": args.backend, "variant": args.variant},
        )
        ladder_rd = profile_codec_ladder(
            primary_ladder, source, backend, args.output / "rd" / "multi_qp_gop65",
            device=args.device, perceptual=True, metrics=metrics,
        )
        primary_rd_path = args.output / "rd" / "multi_qp_gop65" / "rd.json"
        for qp in qps:
            rd_rows = [r for r in ladder_rd["rows"] if r.get("qp") == qp]
            by_stage: dict[int, list[dict[str, Any]]] = {}
            for r in rd_rows:
                if not r["intra"] or not backend.capabilities.supports_qp:
                    by_stage.setdefault(int(r["stage"]), []).append(r)
            for stg, grp in sorted(by_stage.items()):
                tot_bytes = sum(int(x["bytes"]) for x in grp)
                tot_frames = sum(int(x["frames"]) for x in grp)
                mbps = tot_bytes * 8.0 / (tot_frames / float(source.fps)) / 1e6
                d1_rows.append({
                    "backend": args.backend, "variant": args.variant or "", "qp": qp, "stage": stg,
                    "mbps": round(mbps, 4),
                    "psnr_db": round(float(np.mean([x["mean_frame_psnr"] for x in grp])), 3),
                    "ms_ssim": round(float(np.mean([x["ms_ssim"] for x in grp])), 4),
                    "lpips": round(float(np.mean([x["lpips"] for x in grp])), 4),
                    "decode_ms": round(float(np.median([x["decode_ms"] for x in grp])), 2),
                    "encode_ms": round(float(np.median([x["encode_ms"] for x in grp])), 2),
                })
    else:
        for qp in qps:
            tag = f"qp{qp}" if qp is not None else "native"
            asset = encode_video(
                source, backend, args.output / "assets" / tag,
                qp=qp, gop_frames=129, effective={"backend": args.backend, "variant": args.variant},
            )
            rd = profile_codec(asset, source, backend, args.output / "rd" / tag, device=args.device, perceptual=True)
            if primary_asset is None or qp == args.qp:
                primary_asset = asset
                primary_rd_path = args.output / "rd" / tag / "rd.json"
            by_stage_s: dict[int, list[dict[str, Any]]] = {}
            for r in rd["rows"]:
                if not r["intra"] or not backend.capabilities.supports_qp:
                    by_stage_s.setdefault(int(r["stage"]), []).append(r)
            for stg, grp in sorted(by_stage_s.items()):
                tot_bytes = sum(int(x["bytes"]) for x in grp)
                tot_frames = sum(int(x["frames"]) for x in grp)
                mbps = tot_bytes * 8.0 / (tot_frames / float(source.fps)) / 1e6
                d1_rows.append({
                    "backend": args.backend, "variant": args.variant or "", "qp": qp, "stage": stg,
                    "mbps": round(mbps, 4),
                    "psnr_db": round(float(np.mean([x["mean_frame_psnr"] for x in grp])), 3),
                    "ms_ssim": round(float(np.mean([x["ms_ssim"] for x in grp])), 4),
                    "lpips": round(float(np.mean([x["lpips"] for x in grp])), 4),
                    "decode_ms": round(float(np.median([x["decode_ms"] for x in grp])), 2),
                    "encode_ms": round(float(np.median([x["encode_ms"] for x in grp])), 2),
                })
    write_csv(args.output / "d1_d6_static_rd.csv", d1_rows)
    print(f"[D1/D6] wrote {len(d1_rows)} static RD rows -> {args.output / 'd1_d6_static_rd.csv'}", flush=True)

    assert (primary_asset is not None or primary_ladder is not None) and primary_rd_path is not None
    decoder = backend.create_decoder(isolated=False)
    try:
        # D2: Infinite bandwidth compute & playback audit
        d2_rows = [
            _run_cbr(
                backend=backend, codec_cfg=codec_cfg, source=source, asset=primary_asset,
                asset_ladder=primary_ladder, prior_path=prior_path, rd_path=None, metrics=metrics,
                decoder=decoder, bandwidth_mbps=1000.0, policy=pol, delay_ms=2000, buffer_max_s=16.0,
                rtt_ms=0.0,
            )
            for pol in ("full_only", "prefix_only", "vod_waterfill")
        ]
        write_csv(args.output / "d2_infinite_bw.csv", d2_rows)
        print("[D2] Infinite BW:", json.dumps(d2_rows, indent=2), flush=True)

        # D3 & D4: Constant bandwidth sweep (legacy prefix_only vs vod_waterfill vs oracle)
        d3_rows = []
        for bw in (0.5, 1.0, 2.0, 5.0, 10.0):
            for pol, rd_p in (("prefix_only", None), ("vod_waterfill", None), ("oracle", primary_rd_path)):
                row = _run_cbr(
                    backend=backend, codec_cfg=codec_cfg, source=source, asset=primary_asset,
                    asset_ladder=primary_ladder, prior_path=prior_path, rd_path=rd_p, metrics=metrics,
                    decoder=decoder, bandwidth_mbps=bw, policy=pol, delay_ms=2000, buffer_max_s=16.0,
                )
                d3_rows.append(row)
                print(
                    f"[D3/D4] bw={bw:4.1f}Mbps {pol:14s} | PSNR={row['mean_psnr_db']:.2f} "
                    f"LPIPS={row['lpips']:.4f} sent={row['sent_mbps']:.2f}Mbps util={row['bw_util']:.2f} "
                    f"waste={row['waste_ratio']:.4f} stall={row['stall_s']:.2f}s",
                    flush=True,
                )
        write_csv(args.output / "d3_d4_cbr_oracle.csv", d3_rows)

        # D5: Buffer scaling ablation at 3.0 Mbps
        d5_rows = []
        for buf_s in (1.0, 2.0, 4.0, 8.0, 16.0):
            row = _run_cbr(
                backend=backend, codec_cfg=codec_cfg, source=source, asset=primary_asset,
                asset_ladder=primary_ladder, prior_path=prior_path, rd_path=None, metrics=metrics,
                decoder=decoder, bandwidth_mbps=3.0, policy="vod_waterfill",
                delay_ms=min(2000, int(buf_s * 500)),
                buffer_max_s=buf_s,
                vod_safe_buffer_s=min(4.0, buf_s * 0.4),
            )
            d5_rows.append(row)
        write_csv(args.output / "d5_buffer_ablation.csv", d5_rows)
        print(f"[D5] Buffer ablation complete -> {args.output / 'd5_buffer_ablation.csv'}", flush=True)
    finally:
        decoder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
