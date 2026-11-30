"""Archive Ordered entropy context immediately before the first P-layer decode."""

import argparse
import hashlib
from itertools import islice
from pathlib import Path

import numpy as np

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.cli import _seed
from adaptivetokstream.media import write_json


def measure(asset, backend, output):
    receiver = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    session = backend.codec.ProgressiveDecodeSession
    decode = session._decode_mask_batch
    result = {"case": backend.identity.backend, "asset_sha256": asset.metadata["payload_sha256"],
              "events": []}

    def capture(self, batch):
        if self.stage == 0 and self.header.chunk_id == 1:
            arrays = {"indexes": self._indexes.copy(), "keep": self._keep.copy()}
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output.with_suffix(".npz"), **arrays)
            result["context"] = {name: {"sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                                         "entries": value.size} for name, value in arrays.items()}
        return decode(self, batch)

    session._decode_mask_batch = capture
    try:
        for packet in islice(asset, 2):
            descriptor = packet.descriptor
            receiver.begin_unit(descriptor)
            receiver.append_bytes(descriptor.unit_id, 0, packet.payload)
            try:
                decoded = receiver.decode(descriptor.unit_id, descriptor.full_stage)
            except ValueError as error:
                result["events"].append({"unit": descriptor.unit_id, "status": "FAIL", "error": str(error)})
                break
            result["events"].append({"unit": descriptor.unit_id, "status": "PASS",
                                     "shape": list(decoded.frames.shape),
                                     "reference_sha256": receiver.decoder.reference_digest()})
            receiver.retire(descriptor.unit_id)
    finally:
        session._decode_mask_batch = decode
        receiver.close()
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _seed(272026)
    asset = VideoAsset.load(args.asset)
    identity = asset.hello.codec
    backend = build_backend(BackendConfig(identity.backend, identity.variant, checkpoint=args.checkpoint))
    if backend.identity != identity or backend.identity.backend not in ("pht_ld", "pht_hts"):
        raise ValueError("probe requires the matching Ordered A3 LD or HT-S runtime")
    measure(asset, backend, args.output)


if __name__ == "__main__":
    main()
