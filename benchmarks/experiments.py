"""Resumable RD, runtime, and trace experiments against audited frame plans."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from adaptivetokstream.asset import (
    VideoAsset,
    VideoAssetLadder,
    cache_key,
    encode_video,
    repository_version,
)
from adaptivetokstream.backends.contracts import ProgressiveBackend
from adaptivetokstream.backends.upstream import checkout, read_json, sha256
from adaptivetokstream.config import Config
from adaptivetokstream.media import PreparedVideo, write_json
from adaptivetokstream.profiling import benchmark, freeze_prior, profile_codec


def verify_source_metadata(metadata: dict, cohort: str) -> None:
    if (metadata.get("width"), metadata.get("height")) != (1920, 1080):
        raise ValueError("experiments require a prepared native 1920×1080 source")
    plans = read_json(checkout("pht_tok") / "configs/sequence_manifest.json")
    allowed = {
        "calibration": plans["training"]["holdout"],
        "historical": plans["validation"],
        "frozen": plans["long_validation"],
    }[cohort]
    if not any(all(metadata.get(key) == value for key, value in row.items()) for row in allowed):
        raise ValueError(f"{cohort} source does not match an audited upstream clip")


def replay_identity(config: Config, backend: ProgressiveBackend, video: PreparedVideo,
                    prior: Path | None, rd: Path | None,
                    asset: VideoAsset | VideoAssetLadder | None,
                    *, perceptual: bool) -> dict[str, Any]:
    inputs = {"trace": config.network.trace_path, "prior": prior, "rd": rd}
    return {
        "schema": 1, "code": repository_version(), "config": config.to_dict(),
        "codec": asdict(backend.identity), "source_sha256": video.metadata["frames_sha256"],
        "fps": str(video.fps), "pts_us": video.pts_us, "perceptual": perceptual,
        "asset": asset.metadata["cache_key"] if asset else None,
        "inputs_sha256": {name: sha256(path) for name, path in inputs.items() if path},
    }


def replay_is_complete(output: Path, key: str) -> bool:
    paths = (output / "simulation.json", output / "evaluation/evaluation.json")
    try:
        return all(read_json(path).get("cache_key") == key for path in paths)
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def _identity(config, backend, video, args, schema):
    trace = config.network.trace_path
    return {
        "config": config.to_dict(), "codec": asdict(backend.identity),
        "source": video.metadata["frames_sha256"], "upstream_split": video.metadata["split"],
        "seed": config.seed, "cohort": args.cohort, "code": repository_version(), "schema": schema,
        "psnr_only": args.psnr_only, "trace_sha256": sha256(trace) if trace else None,
        "prior_sha256": sha256(args.prior) if args.prior else None,
    }


def run_experiments(config, backend, video, args):
    verify_source_metadata(video.metadata, args.cohort)
    base = args.output
    report = base / "manifest.json"
    identity = _identity(config, backend, video, args, 2)
    key = cache_key(identity)
    if report.exists():
        previous = json.loads(report.read_bytes())
        if previous["cache_key"] != key:
            raise ValueError("experiment output belongs to a different source, configuration or revision")
    write_json(report, {"cache_key": key, "effective_config": identity, "command": sys.argv,
                        "optimizer_updates": 0, "test_pixel_reads": 0})
    profiles, by_qp = _static(config, backend, video, args)
    prior = base / "stage-prior.json"
    if args.cohort == "calibration":
        freeze_prior(profiles, prior)
    if args.bench:
        _runtime(config, backend, video, base)
    if args.dynamics:
        _replay(config, backend, video, base, args, by_qp, prior)
    return {"cache_key": key, "physical_rd_profiles": len(profiles), "cohort": args.cohort}


def _static(config, backend, video, args):
    qps = backend.capabilities.qp_candidates or (None,)
    if config.streaming.qp is not None:
        qps = (config.streaming.qp,)
    gop_frames = config.streaming.gop_frames
    if config.streaming.qp is None and backend.capabilities.supports_qp:
        cli_gop = getattr(args, "gop_frames", None)
        gop_frames = cli_gop if cli_gop is not None else (65 if gop_frames == 129 else gop_frames)
    profiles = []
    directories = {}
    for qp in qps:
        label = f"qp{qp}" if qp is not None else "native_budget"
        directory = args.output / label
        asset = encode_video(video, backend, directory / "asset", qp=qp,
                             gop_frames=gop_frames, effective=config.to_dict()["codec"])
        profiles.append(profile_codec(asset, video, backend, directory / "rd",
                                      device=config.codec.device, perceptual=not args.psnr_only))
        directories[qp] = directory
    return profiles, directories


def _runtime(config, backend, video, base):
    qp = config.streaming.qp
    if qp is None:
        qp = backend.capabilities.default_qp
    for mode in ("direct", "incremental"):
        output = base / "runtime" / mode
        if not (output / "runtime.json").exists():
            benchmark(video, backend, qp, output, incremental=mode == "incremental")


def _replay(config, backend, video, base, args, by_qp: dict, prior):
    from adaptivetokstream.simulator import simulate

    options: dict[str, Any] = {"video": video, "save_video": args.save_video}
    if args.prior or prior.exists():
        options["prior_path"] = args.prior or prior
    if config.streaming.mode == "vod":
        if len(by_qp) > 1 and None not in by_qp:
            ladder = VideoAssetLadder({int(qp): VideoAsset.load(d / "asset") for qp, d in by_qp.items()})
            combined_rows = []
            for d in by_qp.values():
                combined_rows.extend(json.loads((d / "rd" / "rd.json").read_bytes())["rows"])
            combined_rd = base / "dynamic_ladder_rd.json"
            write_json(combined_rd, {
                "codec": asdict(backend.identity),
                "source_sha256": video.metadata["frames_sha256"],
                "asset_key": ladder.cache_key,
                "qps": list(ladder.qps),
                "rows": combined_rows,
            })
            options.update(asset_ladder=ladder, rd_path=combined_rd)
        else:
            directory = by_qp.get(backend.capabilities.default_qp, next(iter(by_qp.values())))
            options.update(asset_path=directory / "asset", rd_path=directory / "rd" / "rd.json")
    simulate(config, backend, base / "dynamic", **options)
