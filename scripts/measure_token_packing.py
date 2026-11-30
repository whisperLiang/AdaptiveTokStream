"""Compare the preserved MSB-first representation on actual AdapTok IDs."""

import argparse
import statistics
import time
from pathlib import Path

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.adaptok import deserialize_layers
from adaptivetokstream.backends.token_ids import pack_ids
from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import write_json


def original(ids):
    value = 0
    for token in ids:
        value = (value << 13) | int(token)
    bits = 13 * len(ids)
    return (value << (-bits % 8)).to_bytes((bits + 7) // 8, "big")


def measure(fn, ids):
    observations = []
    for _ in range(3):
        began = time.perf_counter()
        coded = fn(ids)
        observations.append((time.perf_counter() - began) * 1000)
    return coded, observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    archive = VideoAsset.load(args.asset)
    unit = next(iter(archive))
    d = unit.descriptor
    stride = int(d.codec.variant[1:])
    tiles = {128: 135, 96: 220}[stride]
    ids = deserialize_layers(unit.payload, d.prefixes, tiles, stride, d.width, d.height, d.valid_frames)
    last_layer = ids[:, :, 256:].ravel()
    a, old = measure(original, last_layer)
    b, current = measure(pack_ids, last_layer)
    if b != a:
        raise RuntimeError("13-bit packing no longer matches the frozen representation")
    write_json(args.output, {"asset_sha256": sha256(args.asset / "units.bin"),
                             "tiles": tiles, "ids": last_layer.size, "serialized_bytes": len(a),
                             "original_ms": old, "vectorized_ms": current,
                             "median_speedup": statistics.median(old) / statistics.median(current),
                             "byte_identical": True})


if __name__ == "__main__":
    main()
