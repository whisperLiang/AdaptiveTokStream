"""Measure predictive decoding output paths using the same pre-encoded 1080p input."""

import argparse
import time
from pathlib import Path

import numpy as np

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import write_json
from adaptivetokstream.profiling import latency_summary, write_csv


def _measure_repeat(decoder, asset, output, repeat, host_pool):
    decoder.reset()
    rows = []
    for index, packet in enumerate(asset):
        rows.append(_measure_unit(decoder, packet, output, repeat, warmup=index < 2, host_pool=host_pool))
    return rows


def _pinned_host(host_pool, shape):
    if shape not in host_pool:
        import torch

        host_pool[shape] = torch.empty(shape, dtype=torch.float32, pin_memory=True).numpy()
    return host_pool[shape]


def _measure_unit(decoder, packet, output, repeat, *, warmup, host_pool):
    d = packet.descriptor
    began = time.perf_counter()
    host = _pinned_host(host_pool, (d.valid_frames, 3, d.height, d.width)) if output == "host" else None
    options = {"host_output": host} if host is not None else {}
    try:
        decoded = decoder.decode_fragment(d, 0, packet.payload, d.full_stage, render=output != "core", **options)
    except (ValueError, RuntimeError) as error:
        raise RuntimeError(f"{output} repeat {repeat} unit {d.unit_id}: {error}") from error
    elapsed = (time.perf_counter() - began) * 1000
    if not decoded.reference_committed or (decoded.frames is None) != (output in ("core", "host")):
        raise ValueError("decoder did not return the requested output and reference")
    cost = decoded.cost
    decoder.retire(d.unit_id)
    return {"output": output, "repeat": repeat, "unit": d.unit_id, "frames": d.valid_frames,
            "warmup": warmup, "elapsed_ms": elapsed, "native_ms": cost.native_ms,
            "host_or_ipc_ms": max(0.0, elapsed - (cost.native_ms or cost.elapsed_ms)),
            "ipc_ms": cost.ipc_ms, "ipc_bytes": cost.ipc_bytes, "shared_output_bytes": cost.shared_output_bytes,
            "entropy_dispatch_ms": cost.entropy_ms, "display_dispatch_and_sync_ms": cost.reconstruction_ms}


def _summary(rows):
    result = {}
    for output in dict.fromkeys(r["output"] for r in rows):
        data = [r for r in rows if r["output"] == output and not r["warmup"]]
        if not data:
            raise ValueError("the workload must continue past both warm-up units")
        frames = sum(r["frames"] for r in data)
        result[output] = {"steady_samples": len(data), "frames": frames,
                          "fps": frames * 1000 / sum(r["elapsed_ms"] for r in data),
                          "elapsed_ms": latency_summary([r["elapsed_ms"] for r in data]),
                          "output_stage_ms": latency_summary([r["host_or_ipc_ms"] for r in data])}
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--paths", nargs="+", choices=("core", "gpu", "host", "worker"),
                        default=("core", "gpu", "host", "worker"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    _seed(272026)
    asset = VideoAsset.load(args.asset)
    identity, caps = asset.hello.codec, asset.hello.capabilities
    is_progressive = identity.backend.startswith("pht_")
    variant = identity.variant if (is_progressive or identity.variant != "official") else None
    backend = build_backend(BackendConfig(identity.backend, variant,
                                          caps.layers if is_progressive else None,
                                          caps.reference_stage if is_progressive else None,
                                          checkpoint=args.checkpoint))
    if (backend.identity, backend.capabilities) != (identity, caps):
        raise ValueError("decoder and asset identities disagree")
    rows = []
    host_pool: dict[tuple[int, ...], np.ndarray] = {}
    for output in dict.fromkeys(args.paths):
        decoder = backend.create_decoder(isolated=output == "worker")
        try:
            for repeat in range(args.repeats):
                rows.extend(_measure_repeat(decoder, asset, output, repeat, host_pool))
        finally:
            decoder.close()
    write_csv(args.output / "stage_costs.csv", rows)
    write_json(args.output / "summary.json", {
        "backend": identity.backend, "payload_sha256": asset.metadata["payload_sha256"],
        "source_sha256": asset.metadata["effective_config"]["source_sha256"], "gpu": torch.cuda.get_device_name(),
        "repeats": args.repeats, "warmup_units": 2, "geometries": [asset.hello.width, asset.hello.height],
        "output": _summary(rows),
    })


if __name__ == "__main__":
    main()
