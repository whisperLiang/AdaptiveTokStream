"""Replay predeclared conditions with one loaded codec in each backend process."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from adaptivetokstream.asset import (
    VideoAsset,
    VideoAssetLadder,
    cache_key,
    encode_video,
    encode_video_ladder,
    load_vod_asset,
)
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display
from adaptivetokstream.media import (
    FrameAssembler,
    PreparedVideo,
    read_prepared,
    read_prepared_metadata,
    write_json,
)
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.profiling import profile_codec, profile_codec_ladder, write_csv
from adaptivetokstream.simulator import Simulation, configured_trace, make_hello, scheduler_for
from benchmarks.experiments import (
    replay_identity,
    replay_is_complete,
    verify_source_metadata,
)


class DisplayEvaluator:
    """The evaluation callback scores the pixels emitted by the playback state machine."""

    def __init__(self, source: PreparedVideo, metrics: QualityMetrics):
        self.source = source
        self.metrics = metrics
        self.buffer: list[np.ndarray] = []
        self.records: list[dict] = []
        self.seen = 0

    def frame(self, pixels, pts):
        if self.source.pts_us[self.seen] != pts:
            raise ValueError("display and source PTS differ")
        self.buffer.append(pixels.transpose(2, 0, 1))
        self.seen += 1
        if len(self.buffer) >= self.metrics.batch_size:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        first = len(self.records)
        quality = self.metrics.frames(self.source.frames[first:self.seen], np.stack(self.buffer))
        self.records.extend({"frame": i, "pts_us": self.source.pts_us[i], "quality": row}
                            for i, row in enumerate(quality, first))
        self.buffer.clear()

    def finalize(self, report, out):
        self.flush()
        if len(self.records) != len(self.source.pts_us):
            raise RuntimeError("simulation did not emit the entire display timeline")
        display = report["playback"]
        for row, event in zip(self.records, display, strict=True):
            row["on_time"] = bool(event["stage"] and not event["missed"])
        scores = _summarize_display(self.records)
        scores.update(_qoe_metrics(report, display, len(display)))
        scores["cache_key"] = report["cache_key"]
        write_csv(out / "display_metrics.csv", [{k: v for k, v in r.items() if k != "quality"} | r["quality"]
                                                 for r in self.records])
        write_json(out / "evaluation.json", scores)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    return parser.parse_args()


def config_from(request):
    codec = request["codec"]
    codec["checkpoint"] = Path(codec["checkpoint"])
    return Config(BackendConfig(**codec), NetworkConfig(**request["network"]), StreamingConfig())


def replay(cfg, backend, source, metrics, spec, decoder, encoder, asset, prior, rd, *, perceptual,
           warmup=None, asset_ladder: VideoAssetLadder | None = None):
    network = replace(cfg.network, trace_path=Path(spec["trace"]))
    streaming = replace(cfg.streaming, mode=spec["mode"], policy=spec["policy"],
                        delay_ms=spec["delay_ms"], fixed_stage=spec.get("fixed_stage"))
    opts = replace(cfg, network=network, streaming=streaming, seed=spec["seed"]).validate()
    folder = Path(spec["output"])
    use_rd = rd if spec["policy"] in ("oracle", "content", "deadline_mpc") else None
    vod_ref = asset if asset is not None else asset_ladder
    identity = replay_identity(opts, backend, source, prior, use_rd, vod_ref, perceptual=perceptual)
    if warmup:
        identity["warmup_train_sha256"] = warmup["source_sha256"]
    key = cache_key(identity)
    if replay_is_complete(folder, key):
        return False
    hello = make_hello(opts, backend, asset, source, asset_ladder=asset_ladder)
    trace = configured_trace(opts)
    future = trace.finish if streaming.policy == "oracle" else None
    asset_key = (
        asset.metadata["cache_key"] if asset is not None
        else (asset_ladder.cache_key if asset_ladder is not None else None)
    )
    scheduler = scheduler_for(opts, prior, use_rd, future, hello=hello, asset_key=asset_key)
    evaluator = DisplayEvaluator(source, metrics)
    report = Simulation(opts, hello, backend, scheduler, trace, asset, source, evaluator.frame,
                        encoder=encoder, decoder=decoder, asset_ladder=asset_ladder).run()
    report["effective_config"] = opts.to_dict()
    report["trace"] = {"time_seconds": trace.times, "mbps": trace.mbps}
    report["asset_identity"] = asset_key
    report.update(cache_key=key, replay_identity=identity, command=sys.argv,
                  optimizer_updates=0, test_pixel_reads=0)
    if warmup:
        report["warmup"] = warmup
    evaluator.finalize(report, folder / "evaluation")
    write_json(folder / "simulation.json", report)
    return True


def run(request):
    cfg = config_from(request)
    path = Path(request["prepared"])
    verify_source_metadata(read_prepared_metadata(path), "frozen")
    source = read_prepared(path)
    _seed(request["seed"])
    backend = build_backend(cfg.codec)
    mode = request["mode"]
    prior = Path(request["prior"])
    asset = asset_ladder = rd = encoder = None
    if mode == "vod":
        asset, asset_ladder = load_asset(request, source, backend)
        if request.get("offline_rd"):
            rd = prepare_rd(request, asset, asset_ladder, source, backend, cfg)
    else:
        encoder = backend.create_encoder()
    decoder = backend.create_decoder(
        isolated=mode == "live" and backend.capabilities.isolate_native_peers)
    perceptual = not request.get("psnr_only", False)
    metrics = QualityMetrics(cfg.codec.device, perceptual=perceptual)
    failures = []
    try:
        warmup = None
        if supplied := request.get("warmup_train"):
            if encoder is None:
                raise ValueError("round-trip Train warmup requires a Live encoder")
            path = Path(supplied)
            verify_source_metadata(read_prepared_metadata(path), "calibration")
            warmup = warm_live(backend, read_prepared(path), encoder, decoder)
        for spec in request["scenarios"]:
            folder = Path(spec["output"])
            try:
                ran = replay(cfg, backend, source, metrics, spec, decoder, encoder, asset, prior, rd,
                             perceptual=perceptual, warmup=warmup, asset_ladder=asset_ladder)
                print(f"{folder.name} {'complete' if ran else 'cached'}", flush=True)
            except (RuntimeError, ValueError, OSError) as error:
                print(f"{folder.name}: {error}", flush=True)
                failures.append({"scenario": folder.name, "error": str(error)})
    finally:
        decoder.close()
        if encoder is not None:
            encoder.close()
    write_json(Path(request["batch_result"]), {"failures": failures, "source_sha256": source.metadata["frames_sha256"],
                                               "conditions": len(request["scenarios"])})
    return int(bool(failures))


def warm_live(backend, source, encoder, decoder):
    """Warm CUDA service on Train pixels, then reset the media reference state."""
    caps = backend.capabilities
    receiver = ProgressiveReceiver(decoder, backend.identity, caps)
    qps = caps.qp_candidates[:2] or (None,)
    units = 0
    began = perf_counter()
    for qp in qps:
        plan = FrameAssembler(source, caps, 0)
        for _ in range(2):
            ready = plan.take(len(source.pts_us))
            if ready is None:
                raise ValueError("Train warmup requires two native coding units")
            frames, intra = ready
            unit = encoder.encode(frames, qp=qp, force_intra=intra)
            d = unit.descriptor
            receiver.begin_unit(d)
            receiver.append_bytes(d.unit_id, 0, unit.payload)
            receiver.decode(d.unit_id, d.full_stage)
            receiver.retire(d.unit_id)
            units += 1
        receiver.reset()
        encoder.reset()
    return {"source_sha256": source.metadata["frames_sha256"], "units": units,
            "qp": qps, "wall_ms": (perf_counter() - began) * 1000}


def load_asset(request, source, backend) -> tuple[VideoAsset | None, VideoAssetLadder | None]:
    path = Path(request["asset"])
    if (path / "asset.json").exists() or (path / "ladder.json").exists():
        asset, ladder = load_vod_asset(path)
        source_sha = (
            asset.metadata["effective_config"]["source_sha256"] if asset is not None
            else next(iter(ladder.assets.values())).metadata["effective_config"]["source_sha256"]  # type: ignore[union-attr]
        )
        if source_sha != source.metadata["frames_sha256"]:
            raise ValueError("VOD asset source differs from the frozen replay source")
        return asset, ladder
    if backend.capabilities.supports_qp:
        return None, encode_video_ladder(
            source, backend, path, gop_frames=65, effective=request["codec"],
        )
    return encode_video(source, backend, path, qp=None, gop_frames=129,
                        effective=request["codec"]), None


def prepare_rd(request, asset, asset_ladder, source, backend, cfg):
    path = Path(request["offline_rd"])
    if not (path / "rd.json").is_file():
        if asset_ladder is not None:
            profile_codec_ladder(asset_ladder, source, backend, path,
                                 device=cfg.codec.device, perceptual=False)
        else:
            profile_codec(asset, source, backend, path, device=cfg.codec.device, perceptual=False)
    return path / "rd.json"


if __name__ == "__main__":
    args = arguments()
    raise SystemExit(run(json.loads(args.request.read_bytes())))
