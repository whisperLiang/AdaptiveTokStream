"""Retain representative physical PCUs and the exact identity needed to replay them."""

import argparse
from dataclasses import asdict
from pathlib import Path

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.upstream import sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.protocol import write_hello, write_unit


def retain(source: Path, output: Path, count: int) -> None:
    archive = VideoAsset.load(source)
    if count < 1 or count > len(archive.units):
        raise ValueError("requested representative unit count is outside the asset")
    output.mkdir(parents=True, exist_ok=True)
    (output / "hello.bin").write_bytes(write_hello(archive.hello))
    rows = []
    with (output / "units.bin").open("wb") as stream:
        for i, unit in enumerate(archive):
            if i == count:
                break
            offset = stream.tell()
            stream.write(unit.payload)
            d = unit.descriptor
            rows.append({"descriptor": asdict(d), "unit_message_hex": write_unit(d).hex(),
                         "offset": offset, "bytes": d.full_size})
    write_json(output / "manifest.json", {
        "source_sha256": archive.metadata["effective_config"]["source_sha256"],
        "asset_cache_key": archive.metadata["cache_key"], "units_file_sha256": sha256(output / "units.bin"),
        "hello_file_sha256": sha256(output / "hello.bin"), "units": rows,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--asset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--units", type=int, default=2)
    args = p.parse_args()
    retain(args.asset, args.output, args.units)


if __name__ == "__main__":
    main()
