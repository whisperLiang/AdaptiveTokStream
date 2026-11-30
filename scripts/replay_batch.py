"""Replay predeclared conditions with one loaded codec in each backend process."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from adaptivetokstream.asset import VideoAsset, cache_key, encode_video
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.evaluation import _qoe_metrics, _summarize_display
from adaptivetokstream.experiments import (
    replay_identity,
    replay_is_complete,
    verify_source_metadata,
)
from adaptivetokstream.media import PreparedVideo, read_prepared, read_prepared_metadata, write_json
from adaptivetokstream.metrics import QualityMetrics
from adaptivetokstream.profiling import profile_codec, write_csv
from adaptivetokstream.simulator import Simulation, configured_trace, make_hello, scheduler_for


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


def replay(cfg, backend, source, metrics, spec, decoder, encoder, asset, prior, rd, *, perceptual):
    network = replace(cfg.network, trace_path=Path(spec["trace"]))
    streaming = replace(cfg.streaming, mode=spec["mode"], policy=spec["policy"],
                        delay_ms=spec["delay_ms"], fixed_stage=spec.get("fixed_stage"))
    opts = replace(cfg, network=network, streaming=streaming, seed=spec["seed"]).validate()
    folder = Path(spec["output"])
    use_rd = rd if spec["policy"] in ("oracle", "content", "deadline_mpc") else None
    identity = replay_identity(opts, backend, source, prior, use_rd, asset, perceptual=perceptual)
    key = cache_key(identity)
    if replay_is_complete(folder, key):
        return False
    hello = make_hello(opts, backend, asset, source)
    trace = configured_trace(opts)
    future = trace.finish if streaming.policy == "oracle" else None
    scheduler = scheduler_for(opts, prior, use_rd, future, hello=hello,
                              asset_key=asset.metadata["cache_key"] if asset else None)
    evaluator = DisplayEvaluator(source, metrics)
    report = Simulation(opts, hello, backend, scheduler, trace, asset, source, evaluator.frame,
                        encoder=encoder, decoder=decoder).run()
    report["effective_config"] = opts.to_dict()
    report["trace"] = {"time_seconds": trace.times, "mbps": trace.mbps}
    report["asset_identity"] = asset.metadata["cache_key"] if asset else None
    report.update(cache_key=key, replay_identity=identity, command=sys.argv,
                  optimizer_updates=0, test_pixel_reads=0)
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
    asset = rd = encoder = None
    if mode == "vod":
        asset = load_asset(request, source, backend)
        if request.get("offline_rd"):
            rd = prepare_rd(request, asset, source, backend, cfg)
    else:
        encoder = backend.create_encoder()
    decoder = backend.create_decoder(
        isolated=mode == "live" and backend.capabilities.isolate_native_peers)
    perceptual = not request.get("psnr_only", False)
    metrics = QualityMetrics(cfg.codec.device, perceptual=perceptual)
    failures = []
    try:
        for spec in request["scenarios"]:
            folder = Path(spec["output"])
            try:
                ran = replay(cfg, backend, source, metrics, spec, decoder, encoder, asset, prior, rd,
                             perceptual=perceptual)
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


def load_asset(request, source, backend):
    path = Path(request["asset"])
    if (path / "asset.json").exists():
        asset = VideoAsset.load(path)
        if asset.metadata["effective_config"]["source_sha256"] != source.metadata["frames_sha256"]:
            raise ValueError("VOD asset source differs from the frozen replay source")
        return asset
    qp = 32 if backend.capabilities.supports_qp else None
    return encode_video(source, backend, path, qp=qp, gop_frames=129,
                        effective=request["codec"])


def prepare_rd(request, asset, source, backend, cfg):
    path = Path(request["offline_rd"])
    if not (path / "rd.json").is_file():
        profile_codec(asset, source, backend, path, device=cfg.codec.device, perceptual=False)
    return path / "rd.json"


if __name__ == "__main__":
    args = arguments()
    raise SystemExit(run(json.loads(args.request.read_bytes())))
