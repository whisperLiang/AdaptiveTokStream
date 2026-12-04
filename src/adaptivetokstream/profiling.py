"""Measure true code lengths and recovered pixels using the receiver contract."""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .asset import VideoAsset, cache_key
from .backends.contracts import ProgressiveBackend
from .buffer import ProgressiveReceiver
from .media import FrameAssembler, PreparedVideo, write_json
from .metrics import QualityMetrics, aggregate_quality
from .protocol import data_wire_bytes, write_unit


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        csv_writer = csv.DictWriter(file, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(rows)


def latency_summary(values: list[float]) -> dict[str, float]:
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)}


def profile_codec(asset: VideoAsset, video: PreparedVideo, backend: ProgressiveBackend,
                  output: Path, *, device: str, perceptual: bool = True) -> dict[str, Any]:
    if asset.hello.codec != backend.identity or asset.hello.pts_us != video.pts_us:
        raise ValueError("source/decoder does not match the VOD asset identity")
    if asset.metadata["effective_config"]["source_sha256"] != video.metadata["frames_sha256"]:
        raise ValueError("profile pixels differ from the encoded source")
    key = cache_key({"asset": asset.metadata["cache_key"], "device": device,
                     "perceptual": perceptual, "profile": 1})
    manifest = output / "rd.json"
    if manifest.is_file():
        cached = json.loads(manifest.read_bytes())
        if cached["cache_key"] != key:
            raise ValueError("output contains a profile with a different method or source")
        return cached
    began = time.perf_counter()
    metrics = QualityMetrics(device, perceptual)
    receiver = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    costs, records, frames = _profile_units(asset, video, metrics, receiver)
    receiver.close()
    result = {"codec": asdict(backend.identity), "source_sha256": video.metadata["frames_sha256"],
              "cache_key": key, "asset_key": asset.metadata["cache_key"], "rows": records,
              "precompute_ms": (time.perf_counter() - began) * 1000,
              "asset_storage_bytes": asset.metadata["storage_bytes"],
              "profile_storage_bytes": 0}
    write_csv(output / "frames.csv", frames)
    write_csv(output / "decode_costs.csv", costs)
    write_csv(output / "curve.csv", summarize_rd(records, asset))
    result["profile_storage_bytes"] = sum((output / file).stat().st_size for file in
                                         ("frames.csv", "decode_costs.csv", "curve.csv"))
    write_json(manifest, result)
    return result


def _profile_units(asset, video, metrics, receiver):
    records: list[dict] = []
    frames: list[dict] = []
    costs: list[dict] = []
    for unit, index in zip(asset, asset.units, strict=True):
        d = unit.descriptor
        decodes = _decode_prefixes(unit, receiver)
        source = video.frames[d.frame_ids[0]:d.frame_ids[-1] + 1]
        qualities = metrics.compare_prefixes(source, [r.frames for r in decodes])
        decode_ms = 0.0
        incremental = receiver.capabilities.incremental_entropy_decode
        for result, quality in zip(decodes, qualities, strict=True):
            stage = result.stage
            decode_ms = (decode_ms + result.cost.elapsed_ms) if incremental else result.cost.elapsed_ms
            records.append(_rd_row(d, stage, decode_ms, quality, index.encode_ms))
            costs.append({"unit_id": d.unit_id, "stage": stage, **asdict(result.cost)})
            frames.extend({"unit_id": d.unit_id, "stage": stage, "frame_id": frame, **score}
                          for frame, score in zip(d.frame_ids, quality, strict=True))
    return costs, records, frames


def _decode_prefixes(unit, receiver):
    d = unit.descriptor
    receiver.begin_unit(d)
    begin = 0
    decodes = []
    for stage in range(1, d.full_stage + 1):
        receiver.append_bytes(d.unit_id, d.end_offset(begin), unit.delta(begin, stage))
        decodes.append(receiver.decode(d.unit_id, stage))
        begin = stage
    receiver.retire(d.unit_id)
    return decodes


def _rd_row(d, stage, decode_ms, quality, encode_ms):
    summary = aggregate_quality(quality)
    size = d.end_offset(stage)
    return {"unit_id": d.unit_id, "frames": d.valid_frames, "intra": d.is_intra,
            "qp": d.qp, "stage": stage, "reference_stage": d.reference_stage,
            "bytes": size, "container_bytes": d.container_bytes(stage),
            "wire_bytes": data_wire_bytes(size) + len(write_unit(d)),
            "quality": summary["pooled_psnr"], "decode_ms": decode_ms,
            "encode_ms": encode_ms, **summary}


def summarize_rd(rows: list[dict], asset: VideoAsset) -> list[dict]:
    n = len(asset.hello.pts_us)
    seconds = (asset.hello.pts_us[-1] - asset.hello.pts_us[0]) / 1e6 + 1 / float(asset.fps)
    max_stage = asset.hello.capabilities.layers
    groups: dict[int, dict[int, dict]] = {}
    for row in rows:
        groups.setdefault(row["unit_id"], {})[row["stage"]] = row
    return [_curve_point(stage, groups, n, seconds, asset.hello.width * asset.hello.height)
            for stage in range(1, max_stage + 1)]


def _curve_point(stage, groups, count, seconds, pixels):
    from .metrics import psnr

    chosen = [options[min(stage, len(options))] for options in groups.values()]
    average = {key: sum(r[key] * r["frames"] for r in chosen) / count
               for key in ("mse", "mean_frame_psnr", "ms_ssim", "lpips", "dists") if key in chosen[0]}
    size = sum(r["bytes"] for r in chosen)
    wire = sum(r["wire_bytes"] for r in chosen)
    return {"stage": stage, "frames": count, "bytes": size, "wire_bytes_without_hello": wire,
            "container_bytes": sum(r["container_bytes"] for r in chosen),
            "mbps": 8 * size / seconds / 1e6, "wire_mbps_without_hello": 8 * wire / seconds / 1e6,
            "bpp": 8 * size / (count * pixels), "pooled_psnr": psnr(average["mse"]), **average,
            "closed_reference_chain": all(r["stage"] >= r["reference_stage"] for r in chosen)}


def freeze_prior(profiles: list[dict], output: Path) -> dict:
    grouped: dict[tuple, list[dict]] = {}
    for profile in profiles:
        for row in profile["rows"]:
            grouped.setdefault((row["intra"], row["qp"], row["stage"]), []).append(row)
    rows = []
    for (intra, qp, stage), samples in grouped.items():
        count = sum(r["frames"] for r in samples)
        rows.append({"intra": intra, "qp": qp, "stage": stage,
                     "quality": sum(r["quality"] * r["frames"] for r in samples) / count,
                     "decode_ms": statistics.median(r["decode_ms"] for r in samples),
                     "wire_bytes_per_frame": sum(r["wire_bytes"] for r in samples) / count,
                     "units": len(samples), "frames": count})
    result = {"cohort": "calibration", "profiles": [p["cache_key"] for p in profiles],
              "codec": profiles[0]["codec"], "rows": rows}
    write_json(output, result)
    return result


def benchmark(video: PreparedVideo, backend: ProgressiveBackend, qp: int | None, output: Path,
              *, repeats: int = 3, incremental: bool = False) -> dict:
    if repeats < 1:
        raise ValueError("benchmark needs at least one repetition")
    import torch

    began = time.perf_counter()
    tx = backend.create_encoder()
    encoder_load_ms = (time.perf_counter() - began) * 1000
    began = time.perf_counter()
    rx = ProgressiveReceiver(
        backend.create_decoder(isolated=backend.capabilities.isolate_native_peers),
        backend.identity, backend.capabilities)
    decoder_load_ms = (time.perf_counter() - began) * 1000
    torch.cuda.reset_peak_memory_stats()
    rows = []
    try:
        for repeat in range(repeats):
            tx.reset()
            rx.reset()
            queue = FrameAssembler(video, backend.capabilities, 0)
            rows.extend(_benchmark_repeat(queue, tx, rx, qp, repeat, incremental))
    finally:
        tx.close()
        rx.close()
    steady = [r for r in rows if not r["warmup"]] or rows
    frames = sum(r["frames"] for r in steady)
    result = {"codec": asdict(backend.identity), "source_sha256": video.metadata["frames_sha256"],
              "qp": qp, "repeats": repeats, "incremental": incremental,
              "steady_frames": frames, "encoder_load_ms": encoder_load_ms,
              "decoder_load_ms": decoder_load_ms, "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
              "ipc_payload_bytes": getattr(rx.decoder, "ipc_bytes", 0),
              "ipc_ms": getattr(rx.decoder, "ipc_ms", 0.0),
              "shared_output_bytes": getattr(rx.decoder, "shared_output_bytes", 0),
              "peak_decoder_worker_gpu_bytes": getattr(rx.decoder, "peak_worker_gpu_bytes", 0),
              "samples": len(steady)}
    for phase in ("encode", "decode", "serial"):
        values = [r[f"{phase}_ms"] for r in steady]
        result[f"{phase}_fps"] = frames * 1000 / sum(values)
        result[f"{phase}_latency_ms"] = latency_summary(values)
    write_csv(output / "runtime.csv", rows)
    write_json(output / "runtime.json", result)
    return result


def _benchmark_repeat(queue, tx, rx, qp, repeat, incremental):
    import torch

    rows: list[dict] = []
    while ready := queue.take(len(queue.video.pts_us)):
        frames, intra = ready
        began = time.perf_counter()
        unit = tx.encode(frames, qp=qp, force_intra=intra)
        torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - began) * 1000
        d = unit.descriptor
        began = time.perf_counter()
        rx.begin_unit(d)
        previous = 0
        first_ms = None
        stages = range(1, d.full_stage + 1) if incremental else (d.full_stage,)
        for stage in stages:
            rx.append_bytes(d.unit_id, d.end_offset(previous), unit.delta(previous, stage))
            last = rx.decode(d.unit_id, stage)
            if first_ms is None:
                first_ms = (time.perf_counter() - began) * 1000
            previous = stage
        rx.retire(d.unit_id)
        decode_ms = (time.perf_counter() - began) * 1000
        rows.append({"repeat": repeat, "unit": d.unit_id, "frames": d.valid_frames,
                     "warmup": len(rows) < 2,
                     "encode_ms": encode_ms, "decode_ms": decode_ms, "first_display_ms": first_ms,
                     "serial_ms": encode_ms + decode_ms, "payload_bytes": d.full_size,
                     "ipc_ms": last.cost.ipc_ms, "ipc_bytes": last.cost.ipc_bytes,
                     "native_decode_ms": last.cost.native_ms, "shared_output_bytes": last.cost.shared_output_bytes,
                     "serialize_ms": getattr(tx, "last_serialize_ms", None),
                     "capture_wait_ms": (d.pts_us[-1] - d.pts_us[0]) / 1000})
    return rows
