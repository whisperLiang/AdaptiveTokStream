"""Resumable experiments for a frozen source and one isolated codec environment."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict

from .asset import cache_key, encode_video, repository_version
from .backends.upstream import sha256
from .media import write_json
from .profiling import benchmark, freeze_prior, profile_codec


def run_experiments(config, backend, video, args):
    if video is None or (video.width, video.height) != (1920, 1080):
        raise ValueError("experiments require a prepared native 1920×1080 source")
    if args.cohort == "calibration" and video.metadata.get("split") != "train":
        raise ValueError("Calibration requires an audited Train clip")
    if args.cohort in ("historical", "frozen") and video.metadata.get("split") != "validation":
        raise ValueError("evaluation requires a frozen, audited Validation clip")
    source = video.metadata["frames_sha256"]
    config_dict = config.to_dict()
    identity = {"config": config_dict, "codec": asdict(backend.identity), "source": source,
                "upstream_split": video.metadata.get("split"), "seed": config.seed,
                "cohort": args.cohort, "code": repository_version(), "psnr_only": args.psnr_only,
                "trace_sha256": sha256(config.network.trace_path) if config.network.trace_path else None,
                "prior_sha256": sha256(args.prior) if args.prior else None}
    key = cache_key(identity)
    base = args.output
    report = base / "manifest.json"
    if report.exists() and json.loads(report.read_bytes())["cache_key"] != key:
        raise ValueError("experiment output belongs to a different configuration, source or revision")
    write_json(report, {"cache_key": key, "effective_config": identity, "command": sys.argv,
                        "optimizer_updates": 0, "test_pixel_reads": 0})
    qps = (config.streaming.qp,) if config.streaming.qp is not None else (
        backend.capabilities.qp_candidates or (None,)
    )
    profiles = []
    for qp in qps:
        label = f"qp{qp}" if qp is not None else "native_budget"
        directory = base / label
        asset = encode_video(video, backend, directory / "asset", qp=qp,
                             gop_frames=config.streaming.gop_frames, effective=config_dict["codec"])
        profiles.append(profile_codec(asset, video, backend, directory / "rd",
                                      device=config.codec.device, perceptual=not args.psnr_only))
    if args.cohort == "calibration":
        freeze_prior(profiles, base / "stage-prior.json")
    if args.bench:
        runtime = base / "runtime"
        for mode in ("direct", "incremental"):
            if not (runtime / mode / "runtime.json").exists():
                benchmark(video, backend, 32 if backend.capabilities.supports_qp else None,
                          runtime / mode, incremental=mode == "incremental")
    if args.dynamics:
        from .simulator import simulate

        qp = 32 if 32 in qps else qps[0]
        label = f"qp{qp}" if qp is not None else "native_budget"
        directory = base / label
        result = simulate(config, backend, base / "dynamic", asset_path=directory / "asset",
                          video=video, prior_path=args.prior or base / "stage-prior.json",
                          rd_path=directory / "rd/rd.json", save_video=args.save_video)
        write_json(base / "dynamic" / "summary.json", result)
    return {"cache_key": key, "physical_rd_profiles": len(profiles), "cohort": args.cohort}
