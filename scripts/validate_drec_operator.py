"""Freeze Train tensors for numerical controls and verify one integer operator on a real GPU."""

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from drec_operator import CudaWSiLU, WSiLUSpec, cpu_w_silu, integer_lut
from probe_predictive import compare_tensors, tensor_snapshot

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.upstream import read_json, sha256
from adaptivetokstream.media import read_prepared_metadata, write_json


def _fraction_bits(values):
    largest = float(np.abs(values).max())
    return min(24, max(0, math.floor(math.log2(32767 / largest)))) if largest else 24


def _freeze(args):
    source = read_prepared_metadata(args.prepared)
    asset = VideoAsset.load(args.asset)
    trace = read_json(args.trace)
    raw = args.trace.with_suffix(".npz")
    if (source["split"] != "train" or asset.metadata["effective_config"]["source_sha256"] != source["frames_sha256"]
            or trace["payload_sha256"] != asset.metadata["payload_sha256"] or trace["trace_sha256"] != sha256(raw)):
        raise ValueError("operator calibration requires a verified Train bitstream and tensor trace")
    fields = ("input", "weight", "bias", "output")
    keys = [next(k for k in trace["trace"]
                 if k.startswith("000_operator_") and k.endswith(f"conv1x1_bias_wsilu.{field}"))
            for field in fields]
    with np.load(raw, allow_pickle=False) as samples:
        x, w, bias, fused = (samples[key] for key in keys)
    rows = x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])
    matrix = w[:, :, 0, 0]
    preactivation = rows.astype(np.float64) @ matrix.astype(np.float64).T + bias
    expected = preactivation / (1 + np.exp(-4 * preactivation))
    spec = WSiLUSpec(_fraction_bits(rows), _fraction_bits(matrix), _fraction_bits(preactivation))
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = args.output / "input.npz"
    np.savez_compressed(bundle, x=x, w=w, bias=bias, fused=fused, expected=expected)
    write_json(args.output / "spec.json", {
        "cohort": "train", "video": source["video"], "source_sha256": source["frames_sha256"],
        "input_sha256": sha256(bundle), "trace_sha256": sha256(raw), "tensor_keys": dict(zip(fields, keys)),
        "spec": asdict(spec), "activation_lut_sha256": tensor_snapshot(integer_lut(spec.activation_bits))[1]["sha256"],
        "rounding": "signed nearest even", "accumulation": "bounded int32 limb products, int64 combination and bias",
        "saturation": [-32768, 32767], "byte_order": "little", "lut_decimal_precision": 50,
        "calibrated_abs_max": {"input": float(np.abs(rows).max()), "weight": float(np.abs(matrix).max()),
                               "preactivation": float(np.abs(preactivation).max())},
    })


def _quantized_input(samples, spec):
    x = samples["x"].transpose(0, 2, 3, 1).reshape(-1, samples["x"].shape[1])
    w = samples["w"][:, :, 0, 0]
    x = np.rint(np.ldexp(x.astype(np.float64), spec.input_bits)).clip(-32768, 32767).astype(np.int16)
    w = np.rint(np.ldexp(w.astype(np.float64), spec.weight_bits)).clip(-32768, 32767).astype(np.int16)
    bias = np.rint(np.ldexp(samples["bias"].astype(np.float64), spec.input_bits + spec.weight_bits)).astype(np.int64)
    return x, w, bias


def _float_controls(samples, torch):
    def apply(dtype, tf32, cudnn, deterministic):
        with torch.backends.cudnn.flags(enabled=cudnn, allow_tf32=tf32, benchmark=False, deterministic=deterministic):
            x, w, b = (torch.from_numpy(samples[k]).to("cuda", dtype=dtype) for k in ("x", "w", "bias"))
            y = torch.nn.functional.conv2d(x, w, b)
            return (y * torch.sigmoid(4 * y)).float().cpu().numpy()

    settings = ((torch.float32, False, True, True), (torch.float32, True, True, True),
                (torch.float32, False, False, False), (torch.float16, False, True, True),
                (torch.bfloat16, False, True, True))
    result = []
    expected = samples["expected"].astype(np.float32)
    for dtype, tf32, cudnn, deterministic in settings:
        output, meta = tensor_snapshot(apply(dtype, tf32, cudnn, deterministic))
        rows = output.transpose(0, 2, 3, 1).reshape(expected.shape).copy()
        result.append({"dtype": str(dtype), "tf32": tf32, "cudnn": cudnn, "cudnn_deterministic": deterministic,
                       "sha256": meta["sha256"], "error_vs_cpu_float64": compare_tensors(expected, rows)})
    return result


def _run(args):
    import torch

    torch.set_num_threads(4)
    manifest = args.bundle / "spec.json"
    lock = read_json(manifest)
    data = args.bundle / "input.npz"
    spec = WSiLUSpec(**lock["spec"])
    lut = tensor_snapshot(integer_lut(spec.activation_bits))[1]["sha256"]
    if sha256(data) != lock["input_sha256"] or lut != lock["activation_lut_sha256"]:
        raise ValueError("integer operator bundle integrity check failed")
    with np.load(data, allow_pickle=False) as samples:
        x, w, bias = _quantized_input(samples, spec)
        golden, _ = tensor_snapshot(cpu_w_silu(x, w, bias, spec))
        kernel = CudaWSiLU(x, w, bias, spec)
        kernel.run()
        torch.cuda.synchronize()
        began = time.perf_counter()
        actual = kernel.run()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - began) * 1000
        values, info = tensor_snapshot(actual)
        fixed = np.ldexp(values.astype(np.float32), -spec.activation_bits)
        expected = samples["expected"].astype(np.float32)
        fused = samples["fused"].astype(np.float32).transpose(0, 2, 3, 1).reshape(expected.shape).copy()
        controls = _float_controls(samples, torch)
    comparison = compare_tensors(golden, values)
    write_json(args.output, {
        "status": "PASS" if comparison["mismatched_elements"] == 0 else "FAIL",
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
        "spec_sha256": sha256(manifest), "result_sha256": info["sha256"],
        "elements": values.size, "check_cpu_vs_cuda": comparison, "single_sample_cuda_ms": elapsed_ms,
        "fixed_point_vs_cpu_float64": compare_tensors(expected, fixed), "unfused_float_controls": controls,
        "h100_fused_vs_cpu_float64": compare_tensors(expected, fused),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.set_defaults(run=_freeze)
    for name in ("prepared", "trace", "asset", "output"):
        freeze.add_argument(f"--{name}", required=True, type=Path)
    run = commands.add_parser("run")
    run.set_defaults(run=_run)
    for name in ("bundle", "output"):
        run.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
