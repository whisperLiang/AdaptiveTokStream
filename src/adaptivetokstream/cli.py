"""Command-line entry points for codec, transport, and experiment workflows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .backends.registry import BackendConfig, backends, build_backend, capabilities
from .config import load_config, set_config
from .scheduler import Policy

_CODEC_COMMANDS = ("doctor", "encode-video", "profile-codec", "benchmark", "simulate",
                   "evaluate", "run-sender", "run-receiver", "socket-demo", "experiments")
_MODES = ("simulate", "run-sender", "socket-demo", "experiments")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="adaptivetokstream", description="Progressive adaptive video streaming")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("list-backends", help="show capabilities without loading model weights")
    prepare = commands.add_parser("prepare-video", help="export native RGB and preserve source PTS")
    prepare.add_argument("--input", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--frames", type=int)
    prepare.add_argument("--start", type=int, default=0)
    prepare.add_argument("--fps")
    for name in _CODEC_COMMANDS:
        cmd = commands.add_parser(name)
        _arguments(cmd, name)
    return p


def _arguments(cmd: argparse.ArgumentParser, name: str) -> None:
    cmd.add_argument("--config", type=Path)
    cmd.add_argument("--backend", choices=backends())
    cmd.add_argument("--variant")
    cmd.add_argument("--layers", type=int)
    cmd.add_argument("--reference-stage", type=int)
    cmd.add_argument("--checkpoint", type=Path)
    cmd.add_argument("--device")
    cmd.add_argument("--output", type=Path, required=name != "doctor")
    if name in ("encode-video", "profile-codec", "benchmark", "evaluate", *_MODES):
        cmd.add_argument("--prepared", type=Path, required=name in (
            "encode-video", "profile-codec", "benchmark", "evaluate", "experiments"))
    if name in ("profile-codec", *_MODES):
        cmd.add_argument("--asset", type=Path, required=name == "profile-codec")
    if name in _MODES:
        _stream_arguments(cmd)
    if name in ("encode-video", "benchmark", *_MODES):
        cmd.add_argument("--qp", type=int)
    if name in ("profile-codec", "evaluate", "experiments"):
        cmd.add_argument("--psnr-only", action="store_true")
    if name == "benchmark":
        cmd.add_argument("--repeats", type=int, default=3)
        cmd.add_argument("--incremental", action="store_true")
    if name == "evaluate":
        cmd.add_argument("--reconstruction", type=Path, required=True)
        cmd.add_argument("--log", type=Path)
    _endpoint_arguments(cmd, name)
    if name == "experiments":
        cmd.add_argument("--cohort", choices=("calibration", "historical", "frozen"), required=True)
        cmd.add_argument("--bench", action="store_true")
        cmd.add_argument("--dynamics", action="store_true")
    cmd.add_argument("--seed", type=int)


def _endpoint_arguments(cmd: argparse.ArgumentParser, name: str) -> None:
    if name == "encode-video":
        cmd.add_argument("--gop-frames", type=int)
    if name in ("run-sender", "run-receiver", "socket-demo"):
        cmd.add_argument("--host", default="127.0.0.1")
        cmd.add_argument("--port", type=int, default=8765)
        cmd.add_argument("--timeout", type=float, default=300)
    if name == "run-receiver":
        cmd.add_argument("--ready-file", type=Path)


def _stream_arguments(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument("--mode", choices=("vod", "live"))
    cmd.add_argument("--policy", choices=[x.value for x in Policy])
    cmd.add_argument("--trace", type=Path)
    cmd.add_argument("--bandwidth-mbps", type=float)
    cmd.add_argument("--rtt-ms", type=float)
    cmd.add_argument("--initial-estimate-mbps", type=float)
    cmd.add_argument("--pacing", choices=("trace", "kernel"))
    cmd.add_argument("--delay-ms", type=int)
    cmd.add_argument("--fixed-stage", type=int)
    cmd.add_argument("--gop-frames", type=int)
    cmd.add_argument("--buffer-max-s", type=float)
    cmd.add_argument("--vod-safe-buffer-s", type=float)
    cmd.add_argument("--prior", type=Path)
    cmd.add_argument("--rd", type=Path)
    cmd.add_argument("--save-video", action="store_true")


def configuration(args):
    cfg = load_config(args.config, validate=False)
    codec = _overrides(args, "backend", "variant", "layers", "reference_stage", "checkpoint", "device")
    if getattr(args, "checkpoint", None) is not None:
        codec["checkpoint"] = args.checkpoint.resolve()
    network = _overrides(args, "bandwidth_mbps", "rtt_ms", "initial_estimate_mbps", "pacing")
    if getattr(args, "trace", None) is not None:
        network["trace_path"] = args.trace.resolve()
    stream = _overrides(
        args, "mode", "policy", "delay_ms", "fixed_stage", "qp",
        "gop_frames", "buffer_max_s", "vod_safe_buffer_s",
    )
    return set_config(cfg, codec=codec, network=network, streaming=stream, seed=args.seed)


def _overrides(args, *keys):
    return {key: value for key in keys if (value := getattr(args, key, None)) is not None}


def _seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def execute(args):
    from .media import prepare_video, read_prepared

    cmd = args.command
    if cmd == "list-backends":
        return {name: asdict(capabilities(BackendConfig(name))) for name in backends()}
    if cmd == "prepare-video":
        return prepare_video(args.input, args.output, args.frames, args.fps, start=args.start)
    cfg = configuration(args)
    if cmd == "doctor":
        return doctor(cfg, args.output)
    if cmd == "evaluate":
        from .evaluation import evaluate_reconstruction

        return evaluate_reconstruction(read_prepared(args.prepared), args.reconstruction, args.log,
                                       args.output, device=cfg.codec.device,
                                       perceptual=not args.psnr_only)
    if cmd in ("run-sender", "run-receiver", "socket-demo"):
        from .socket_runtime import run_command

        return run_command(args, cfg)
    return _run_codec(args, cfg, cmd)


def _run_codec(args, cfg, cmd):
    from .media import read_prepared

    _seed(cfg.seed)
    backend = build_backend(cfg.codec)
    if cmd == "experiments":
        from benchmarks.experiments import verify_source_metadata

        from .media import read_prepared_metadata

        verify_source_metadata(read_prepared_metadata(args.prepared), args.cohort)
    video = read_prepared(args.prepared) if getattr(args, "prepared", None) else None
    return _codec_action(cmd, args, cfg, backend, video)


def _codec_action(cmd, args, cfg, backend, video):
    from .asset import encode_video, encode_video_ladder, load_vod_asset

    if cmd == "encode-video":
        if cfg.streaming.qp is None and backend.capabilities.supports_qp:
            gop = (
                args.gop_frames if getattr(args, "gop_frames", None) is not None
                else (65 if cfg.streaming.gop_frames == 129 else cfg.streaming.gop_frames)
            )
            return encode_video_ladder(
                video, backend, args.output, gop_frames=gop, effective=cfg.to_dict()["codec"],
            ).metadata
        return encode_video(
            video, backend, args.output, qp=cfg.streaming.qp, gop_frames=cfg.streaming.gop_frames,
            effective=cfg.to_dict()["codec"],
        ).metadata
    if cmd == "profile-codec":
        from .profiling import profile_codec, profile_codec_ladder

        asset, ladder = load_vod_asset(args.asset)
        if ladder is not None:
            return profile_codec_ladder(
                ladder, video, backend, args.output,
                device=cfg.codec.device, perceptual=not args.psnr_only,
            )
        assert asset is not None
        return profile_codec(asset, video, backend, args.output,
                             device=cfg.codec.device, perceptual=not args.psnr_only)
    if cmd == "benchmark":
        from .profiling import benchmark

        bench_qp = cfg.streaming.qp if cfg.streaming.qp is not None else backend.capabilities.default_qp
        return benchmark(video, backend, bench_qp, args.output, repeats=args.repeats,
                         incremental=args.incremental)
    if cmd == "simulate":
        from .simulator import simulate

        return simulate(cfg, backend, args.output, asset_path=args.asset, video=video,
                        prior_path=args.prior, rd_path=args.rd, save_video=args.save_video)
    if cmd == "experiments":
        from benchmarks.experiments import run_experiments

        return run_experiments(cfg, backend, video, args)
    raise ValueError(f"unsupported command {cmd}")


def doctor(cfg, output: Path | None) -> dict:
    import platform
    import subprocess
    import sysconfig

    from .backends.upstream import MAIN, PHT_TOK, ROOT, SF_ADAPTOK, checkout, git, sha256
    from .media import write_json

    labels = {"sf_adaptok": SF_ADAPTOK, "pht_tok": PHT_TOK, "adaptok": MAIN}
    report = {"effective_config": cfg.to_dict(), "source_commit": git(ROOT, "rev-parse", "HEAD"),
              "python": platform.python_version(), "python_executable": sys.executable,
              "ext_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
              "upstreams": {name: {"path": str(checkout(name)), "expected": pin}
                            for name, pin in labels.items()}}
    for item in report["upstreams"].values():
        path = Path(item["path"])
        if (path / ".git").exists():
            item["actual"] = git(path, "rev-parse", "HEAD")
            item["submodules"] = git(path, "submodule", "status", "--recursive").splitlines()
    try:
        import torch

        report["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                           "compiled_with_cxx11_abi": torch.compiled_with_cxx11_abi(),
                           "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            report["gpu"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                 "--format=csv,noheader"], text=True
            ).strip()
    except ImportError:
        report["torch"] = None
    if cfg.codec.checkpoint is not None:
        backend = build_backend(cfg.codec)
        report["identity"] = asdict(backend.identity)
        report["extensions"] = {name: {"file": file, "sha256": sha256(Path(file))}
                                for name, file in getattr(backend, "extensions", {}).items()}
    if output is not None:
        write_json(output, report)
    return report


def main() -> None:
    p = parser()
    args = p.parse_args()
    try:
        value = execute(args)
    except (ValueError, OSError, RuntimeError) as exc:
        p.exit(2, f"adaptivetokstream: {exc}\n")
    if getattr(args, "output", None) and args.command not in ("doctor", "prepare-video"):
        print(json.dumps({"command": args.command, "output": str(args.output.resolve())}, ensure_ascii=False))
    else:
        print(json.dumps(value, ensure_ascii=False, indent=2, default=str))
