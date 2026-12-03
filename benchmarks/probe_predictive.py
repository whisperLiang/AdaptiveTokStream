"""Decode a verified PCU asset on its own and compare real GPU receipts."""

import argparse
import csv
import hashlib
import os
import re
import subprocess
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.backends.upstream import read_json, sha256, upstream_import
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import write_json

CASES = ("native_ld", "native_hts", "pht_ld", "pht_hts")
DEVICES = ("h100", "a6000")


def tensor_snapshot(values: Any) -> tuple[np.ndarray, dict]:
    array = values if isinstance(values, np.ndarray) else values.detach().cpu().numpy()
    dtype = array.dtype.newbyteorder("<")
    data = np.array(array, dtype=dtype, order="C", copy=True)
    stride = values.stride() if hasattr(values, "stride") else tuple(
        step // array.itemsize for step in array.strides
    )
    return data, {"shape": list(data.shape), "dtype": dtype.str, "stride": list(stride),
                  "sha256": hashlib.sha256(data.tobytes()).hexdigest()}


def compare_tensors(left: np.ndarray, right: np.ndarray) -> dict:
    if (left.shape, left.dtype) != (right.shape, right.dtype):
        return {"comparable": False}
    size = left.dtype.itemsize
    unequal = (left.view(np.uint8).reshape(-1, size) != right.view(np.uint8).reshape(-1, size)).any(axis=1)
    count = int(unequal.sum())
    finite = np.isfinite(left) & np.isfinite(right)
    error = np.abs(np.subtract(left[finite], right[finite], dtype=np.float64))
    return {"comparable": True, "elements": left.size, "mismatched_elements": count,
            "mismatch_rate": count / left.size if left.size else 0.0,
            "integer_mismatches": count if left.dtype.kind in "iub" else None,
            "first_mismatch": list(map(int, np.unravel_index(unequal.argmax(), left.shape))) if count else None,
            "nonfinite_elements": int(left.size - finite.sum()),
            "max_abs_error": float(error.max(initial=0.0)) if error.size else None,
            "mean_abs_error": float(error.mean()) if error.size else None}


class Trace:
    def __init__(self, decoder: Any, layers: int):
        self.arrays: dict[str, Any] = {}
        self.metadata: dict[str, dict] = {}
        self.unit = -1
        peer = decoder.peer
        self.peer, self.layers = peer, layers
        self._after(peer.intra, "decompress", lambda result: self.record("intra_reconstruction", result["x_hat"]))
        if hasattr(peer, "adapter"):
            self._after(peer.entropy, "decode_z", lambda result: self.record("predictive_hyperlatent", result))
            self._after(peer.adapter, "start_decoding", self._context)
            self._cdf(peer.entropy.y_tables, "predictive_y")
            self._cdf(peer.entropy.z_tables, "predictive_z")
        self._cdf(peer.intra.gaussian_encoder.get_cdf_info(), "intra_y")
        self._cdf(peer.intra.bit_estimator_z.get_cdf_info(), "intra_z")

    def _cdf(self, tables, name):
        for field, values in zip(("cdf", "sizes"), tables, strict=True):
            self.record(f"{name}_{field}", np.asarray(values))

    @staticmethod
    def _after(owner, name, capture):
        original = getattr(owner, name)

        def traced(*args, **kwargs):
            result = original(*args, **kwargs)
            capture(result)
            return result

        setattr(owner, name, traced)

    def _context(self, context):
        self.record("predictive_entropy_indexes", context[0])
        self.record("predictive_keep_mask", context[1])
        if self.unit <= 1:
            keep = self.arrays[f"{self.unit:03d}_predictive_keep_mask"]
            for i, positions in enumerate(self.peer.layout.active(keep, self.layers)):
                self.record(f"layer_{i:02d}_positions", positions)

    def record(self, name: str, values: Any) -> None:
        if self.unit > 1:
            return
        key = name if self.unit < 0 else f"{self.unit:03d}_{name}"
        self.arrays[key], self.metadata[key] = tensor_snapshot(values)

    def decoded(self, decoder: Any) -> None:
        if self.unit > 1:
            return
        peer = decoder.peer
        if not hasattr(peer, "adapter"):
            return
        reference = peer.adapter.reference
        for i, values in enumerate(reference.tensors):
            self.record(f"reference_{i}", values)
        if not reference.intra:
            self.record("predictive_rans_symbols", peer.session.residuals().char())


def _decode_asset(backend: Any, asset: VideoAsset, capture: bool,
                  operators: Any = None) -> tuple[list[dict], Trace | None]:
    decoder = backend.create_decoder()
    receiver = ProgressiveReceiver(decoder, backend.identity, backend.capabilities)
    trace = Trace(decoder, asset.hello.capabilities.layers) if capture else None
    events: list[dict] = []
    try:
        for index, packet in enumerate(asset):
            if trace is not None:
                trace.unit = index
            event = _decode_packet(receiver, packet, trace, operators if index <= 1 else None)
            events.append(event)
            if "error" in event:
                break
    finally:
        receiver.close()
    return events, trace


def _decode_packet(receiver, packet, trace, operators):
    d = packet.descriptor
    event = {"unit": d.unit_id, "intra": d.is_intra, "frames": 0, "bytes": len(packet.payload)}
    if operators is not None:
        operators.begin()
    try:
        _decode_full(receiver, packet, trace, event)
    except (ValueError, RuntimeError) as error:
        event["error"] = str(error)
    finally:
        if operators is not None:
            for index, (name, value) in enumerate(operators.take()):
                trace.record(f"operator_{index:03d}_{name}", value)
    return event


def _decode_full(receiver, packet, trace, event):
    d = packet.descriptor
    receiver.begin_unit(d)
    receiver.append_bytes(d.unit_id, 0, packet.payload)
    decoded = receiver.decode(d.unit_id, d.full_stage)
    pixels, info = tensor_snapshot(decoded.frames)
    if pixels.shape != (d.valid_frames, 3, d.height, d.width) or not np.isfinite(pixels).all():
        raise ValueError("decoder returned invalid RGB")
    event.update(frames=d.valid_frames, display_sha256=info["sha256"])
    if hasattr(receiver.decoder, "reference_digest"):
        event["reference_sha256"] = receiver.decoder.reference_digest()
    if trace is not None:
        trace.decoded(receiver.decoder)
    receiver.retire(d.unit_id)


def _configure_native_trace(backend, args):
    if not (args.native_trace or args.no_cuda_graphs):
        return None
    import ats_native_trace

    ats_native_trace.configure(backend.extensions["inference_extensions_cuda"], not args.no_cuda_graphs)
    return ats_native_trace


@contextmanager
def _fixed_gaussian_cdf(path: Path | None, asset: VideoAsset):
    if path is None:
        yield None
        return
    import torch

    receipt = read_json(path)
    raw = path.with_suffix(".npz")
    if receipt["payload_sha256"] != asset.metadata["payload_sha256"] or receipt["trace_sha256"] != sha256(raw):
        raise ValueError("CDF control requires the origin GPU's receipt for the same encoded asset")
    with np.load(raw, allow_pickle=False) as tensors:
        cdf, sizes = (torch.from_numpy(tensors[f"intra_y_{field}"]) for field in ("cdf", "sizes"))
    distribution = upstream_import("third_party.DCVC.src.models.entropy_models").GaussianEncoder
    original = distribution.update

    def update(self, entropy_coder, skip_thres):
        self.entropy_coder, self.skip_thres = entropy_coder, skip_thres
        self.set_cdf_info(cdf, sizes)
        entropy_coder.set_cdf(*self.get_cdf_info(), 1)

    distribution.update = update
    try:
        yield receipt["trace"]["intra_y_cdf"]["sha256"]
    finally:
        distribution.update = original


def decode(args: argparse.Namespace) -> None:
    import torch

    if args.native_trace or args.no_cuda_graphs:
        # The interposer needs LibTorch and Python symbols. Keep it out of git and nvidia-smi.
        libraries = re.split(r"[ :]+", os.environ.get("LD_PRELOAD", ""))
        os.environ["LD_PRELOAD"] = ":".join(p for p in libraries if not p.endswith("/ats_native_trace.so"))
    _seed(272026)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32
    torch.backends.cudnn.deterministic = args.cudnn_deterministic
    asset = VideoAsset.load(args.asset)
    identity, caps = asset.hello.codec, asset.hello.capabilities
    progressive = identity.backend.startswith("pht_")
    variant = identity.variant if (progressive or identity.variant != "official") else None
    config = BackendConfig(identity.backend, variant,
                           caps.layers if progressive else None, caps.reference_stage if progressive else None,
                           checkpoint=args.checkpoint)
    backend: Any = build_backend(config)
    if (backend.identity, backend.capabilities) != (identity, caps):
        raise ValueError("verified decoder must match the asset HELLO")
    operators = _configure_native_trace(backend, args)
    with _fixed_gaussian_cdf(args.cdf_reference, asset) as cdf_sha256:
        events, trace = _decode_asset(backend, asset, args.capture or args.native_trace,
                                      operators if args.native_trace else None)
    if args.native_trace and (trace is None or not any("operator_" in name for name in trace.metadata)):
        raise RuntimeError("native operator trace had no events. Load the interposer with LD_PRELOAD.")
    status = "PASS" if len(events) == len(asset.units) and all("error" not in e for e in events) else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    path = args.output.with_suffix(".npz")
    if trace is not None:
        np.savez_compressed(path, **trace.arrays)
    write_json(args.output, {
        "status": status, "backend": identity.backend, "geometry": [asset.hello.width, asset.hello.height],
        "payload_sha256": asset.metadata["payload_sha256"], "hello_sha256": asset.metadata["hello_sha256"],
        "weights_sha256": identity.weights_sha256, "events": events, "expected_units": len(asset.units),
        "gpu": torch.cuda.get_device_name(), "sm": torch.cuda.get_device_capability(),
        "pytorch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "tf32": args.tf32, "cudnn_deterministic": args.cudnn_deterministic,
        "native_trace_sha256": sha256(Path(operators.__file__)) if operators is not None else None,
        "graphs_disabled": args.no_cuda_graphs,
        "graphs_disabled_during_operator_capture": args.native_trace,
        "diagnostic_fixed_gaussian_cdf_sha256": cdf_sha256,
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                           "--format=csv,noheader"], text=True).splitlines()[0],
        "extensions_sha256": {key: sha256(Path(value)) for key, value in backend.extensions.items()},
        "trace": trace.metadata if trace is not None else {},
        "trace_sha256": sha256(path) if trace is not None else None,
    })


def _first_mismatch(reference: list[dict], actual: list[dict], field: str) -> int | None:
    return next((left["unit"] for left, right in zip(reference, actual)
                 if right.get(field) is not None and left.get(field) != right[field]), None)


def matrix_entry(reference: dict | None, actual: dict | None) -> dict:
    if reference is None or actual is None:
        return {"status": "BLOCKED", "error": "missing independent decode receipt"}
    for key in ("payload_sha256", "hello_sha256", "expected_units"):
        if reference[key] != actual[key]:
            return {"status": "BLOCKED", "error": f"receipt {key} mismatch"}
    events = actual["events"]
    first_display = _first_mismatch(reference["events"], events, "display_sha256")
    first_reference = _first_mismatch(reference["events"], events, "reference_sha256")
    complete = actual["status"] == reference["status"] == "PASS"
    return {"status": "PASS" if complete and first_display is None and first_reference is None else "FAIL",
            "decode_status": actual["status"], "payload_sha256": actual["payload_sha256"],
            "expected_units": actual["expected_units"], "decoded_units": sum(e["frames"] > 0 for e in events),
            "decoded_frames": sum(e["frames"] for e in events), "first_display_mismatch": first_display,
            "first_reference_mismatch": first_reference,
            "error": next((e["error"] for e in events if "error" in e), None)}


def _receipt_path(root: Path, encoder: str, decoder: str, backend: str) -> Path:
    return root / "decode" / decoder / encoder / f"{backend}.json"


def _read_receipt(path: Path) -> dict | None:
    return read_json(path) if path.is_file() else None


def _csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _trace_rows(left: Path, right: Path) -> list[dict]:
    receipts = (_read_receipt(left), _read_receipt(right))
    original, compared = receipts
    if not original or not compared or not original["trace"] or not compared["trace"]:
        return []
    if any(original[key] != compared[key] for key in ("payload_sha256", "hello_sha256")):
        raise ValueError("numerical comparison requires the same verified byte stream")
    files = (left.with_suffix(".npz"), right.with_suffix(".npz"))
    for file, receipt in zip(files, receipts, strict=True):
        if receipt is None or receipt["trace_sha256"] != sha256(file):
            raise ValueError(f"tensor trace checksum mismatch for {file}")
    with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
        return [_trace_row(name, original["trace"], compared["trace"], a, b) for name in original["trace"]]


def _trace_row(name: str, original: dict, compared: dict, a: Mapping, b: Mapping) -> dict:
    fields = {f"{label}_{key}": value for label, rows in (("origin", original), ("target", compared))
              for key, value in rows.get(name, {}).items()}
    return {"tensor": name, **fields, **(compare_tensors(a[name], b[name]) if name in b else {"comparable": False})}


def compare(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    matrix: list[dict] = []
    divergence: list[dict] = []
    for encoder in DEVICES:
        for decoder in DEVICES:
            for backend in CASES:
                case = {"encoder": encoder, "decoder": decoder, "backend": backend}
                own = _receipt_path(args.root, encoder, encoder, backend)
                target = _receipt_path(args.root, encoder, decoder, backend)
                matrix.append({**case, **matrix_entry(_read_receipt(own), _read_receipt(target))})
                if encoder != decoder:
                    divergence.extend({**case, **row} for row in _trace_rows(own, target))
    _csv(args.output / "cross_gpu_matrix.csv", matrix)
    _csv(args.output / "numerical_divergence.csv", divergence)
    write_json(args.output / "entropy_context_comparison.json", [
        row for row in divergence if row["tensor"].endswith(("indexes", "keep_mask", "hyperlatent", "_cdf"))
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("decode")
    probe.set_defaults(run=decode)
    probe.add_argument("--asset", type=Path, required=True)
    probe.add_argument("--checkpoint", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--capture", action="store_true")
    probe.add_argument("--tf32", action="store_true")
    probe.add_argument("--cudnn-deterministic", action="store_true")
    probe.add_argument("--native-trace", action="store_true")
    probe.add_argument("--no-cuda-graphs", action="store_true")
    probe.add_argument("--cdf-reference", type=Path)
    merge = commands.add_parser("compare")
    merge.set_defaults(run=compare)
    merge.add_argument("--root", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
