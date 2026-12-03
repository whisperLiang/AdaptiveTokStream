"""Compare the paired PHT-Tok public API and unified path on the same 1080p frames."""

import argparse
import time
from pathlib import Path

import torch

from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.backends.upstream import upstream_import
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.media import FrameAssembler, read_prepared, write_json
from adaptivetokstream.profiling import write_csv


def native_rows(model, video, caps, repeats):
    rows = []
    for repeat in range(repeats):
        model._next_frame = 0
        model.tx.key = model.tx.layout = None
        model.rx.key = model.rx.layout = model.rx.session = None
        queue = FrameAssembler(video, caps, 0)
        i = 0
        while ready := queue.take(len(video.pts_us)):
            frames, intra = ready
            start = frames.frame_ids[0]
            reset = not intra and (start + caps.frames_per_unit - 1) % 128 == 0
            began = time.perf_counter()
            packet = model.encode(torch.from_numpy(frames.frames), qp=32, intra=intra, reset=reset)
            torch.cuda.synchronize()
            encoded = time.perf_counter()
            result = model.decode(packet.data)
            torch.cuda.synchronize()
            end = time.perf_counter()
            assert result.frames is not None and result.reference_committed
            rows.append(row("pht_tok", repeat, i, len(frames.frame_ids), began, encoded, end))
            i += 1
    return rows


def adapted_rows(backend, video, repeats):
    encoder = backend.create_encoder()
    peer = backend.create_decoder()
    decoder = ProgressiveReceiver(peer, backend.identity, backend.capabilities)
    rows = []
    try:
        for repeat in range(repeats):
            encoder.reset()
            decoder.reset()
            queue = FrameAssembler(video, backend.capabilities, 0)
            i = 0
            while ready := queue.take(len(video.pts_us)):
                frames, intra = ready
                began = time.perf_counter()
                packet = encoder.encode(frames, qp=32, force_intra=intra)
                torch.cuda.synchronize()
                encoded = time.perf_counter()
                unit = packet.descriptor
                decoder.begin_unit(unit)
                decoder.append_bytes(unit.unit_id, 0, packet.payload)
                result = decoder.decode(unit.unit_id, unit.full_stage)
                decoder.retire(unit.unit_id)
                end = time.perf_counter()
                assert result.frames is not None and result.reference_committed
                rows.append(row("unified", repeat, i, unit.valid_frames, began, encoded, end))
                i += 1
    finally:
        decoder.close()
        encoder.close()
    return rows


def row(method, repeat, unit, count, start, encoded, decoded):
    if unit == 0 and repeat == 0:
        print(f"{method} cold graph pass complete", flush=True)
    return {"method": method, "repeat": repeat, "unit_ordinal": unit, "frames": count,
            "warmup": unit < 2, "encode_ms": (encoded - start) * 1000,
            "decode_ms": (decoded - encoded) * 1000, "serial_ms": (decoded - start) * 1000}


def summarize(rows):
    active = [r for r in rows if not r["warmup"]]
    return {phase: sum(r["frames"] for r in active) * 1000 / sum(r[f"{phase}_ms"] for r in active)
            for phase in ("encode", "decode", "serial")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("pht_ld", "pht_hts"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(272026)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    video = read_prepared(args.prepared)
    b = build_backend(BackendConfig(args.backend, "fp16", checkpoint=args.checkpoint))
    cap = b.capabilities
    native = upstream_import("pht_tok.api").PHTTok(
        args.backend.removeprefix("pht_"), args.checkpoint,
        layers=cap.layers, reference_layers=cap.reference_stage,
    )
    # Initialize the public lazy peers before entering the timed repetitions.
    packet = native.encode(torch.from_numpy(video.frames[:1]), qp=32)
    native.decode(packet.data)
    stock = native_rows(native, video, cap, args.repeats)
    del native
    unified = adapted_rows(b, video, args.repeats)
    left, right = summarize(stock), summarize(unified)
    report = {"source_sha256": video.metadata["frames_sha256"], "backend": args.backend,
              "repeats": args.repeats, "upstream_fps": left, "unified_fps": right,
              "overhead_percent": {k: 100 * (left[k] / right[k] - 1) for k in left}}
    write_csv(args.output / "paired.csv", stock + unified)
    write_json(args.output / "paired.json", report)


if __name__ == "__main__":
    main()
