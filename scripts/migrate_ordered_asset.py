"""Explicit offline migration of pre-encoded Ordered assets across wire-equivalent commits.

Preserves strict runtime CodecIdentity equality by verifying bitstream integrity and
provenance offline, copying `units.bin` verbatim (bit-for-bit identical payload_sha256),
and re-signing `hello.bin` and `asset.json` for the archived upstream commit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import tempfile
import zlib
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from adaptivetokstream.asset import ASSET_SCHEMA, VideoAsset, cache_key
from adaptivetokstream.backends.contracts import CodecIdentity
from adaptivetokstream.backends.upstream import read_json, sha256
from adaptivetokstream.media import write_json
from adaptivetokstream.protocol import write_hello

ARCHIVE_COMMIT = "53a7a207705c54a4e087d1704cc12b58cb610b6f"
AUDITED_EQUIVALENT_ORDERED_COMMITS = frozenset(
    {
        "73946752f8f8b6fe2c93a9954faa7140c1e3c458",
        "cb7104dd50f457f0d6c19cf9fb2d83270fcdac62",
    }
)

_PHT_HEADER_BYTES = 32
_PHT_CRC_BYTES = 4
_PHT_RECORD = struct.Struct(">II")


def _check_migratable_codec(codec: CodecIdentity, target_commit: str) -> None:
    is_ordered_pht = codec.backend in ("pht_ld", "pht_hts")
    is_ordered_native = codec.backend in ("native_ld", "native_hts") and codec.variant in ("drec", "a3-drec", "a4-drec")
    if not (is_ordered_pht or is_ordered_native):
        raise ValueError(
            f"asset codec ({codec.backend}, {codec.variant}) is not an Ordered-pinned codec"
        )
    if codec.upstream_commit == target_commit:
        raise ValueError(f"asset is already pinned to {target_commit}")
    if codec.upstream_commit not in AUDITED_EQUIVALENT_ORDERED_COMMITS:
        raise ValueError(
            f"refusing to migrate unaudited Ordered commit {codec.upstream_commit}"
        )
    if target_commit != ARCHIVE_COMMIT and target_commit not in AUDITED_EQUIVALENT_ORDERED_COMMITS:
        raise ValueError(f"refusing to migrate to unaudited Ordered target {target_commit}")


def _verify_pht_unit_containers(asset: VideoAsset) -> int:
    """Verify PHT1/PHT2 header magic, header CRC32, and prefix record boundaries."""
    checked = 0
    for unit in asset:
        raw = unit.payload
        d = unit.descriptor
        if len(raw) < _PHT_HEADER_BYTES + _PHT_CRC_BYTES:
            raise ValueError(f"unit {d.unit_id} shorter than PHT header")
        magic = raw[:4]
        if magic not in (b"PHT1", b"PHT2"):
            raise ValueError(f"unit {d.unit_id} has unexpected PHT magic {magic!r}")
        header_crc = struct.unpack_from(">I", raw, _PHT_HEADER_BYTES)[0]
        if (zlib.crc32(raw[:_PHT_HEADER_BYTES]) & 0xFFFFFFFF) != header_crc:
            raise ValueError(f"unit {d.unit_id} PHT header CRC32 mismatch")
        offset = _PHT_HEADER_BYTES + _PHT_CRC_BYTES
        record_idx = 0
        while offset < len(raw):
            if offset + _PHT_RECORD.size > len(raw):
                raise ValueError(f"unit {d.unit_id} truncated record header at offset {offset}")
            rec_len, rec_crc = _PHT_RECORD.unpack_from(raw, offset)
            offset += _PHT_RECORD.size
            body = raw[offset : offset + rec_len]
            if len(body) != rec_len:
                raise ValueError(f"unit {d.unit_id} truncated record body at record {record_idx}")
            expected_crc = zlib.crc32(body, record_idx + 1 if magic == b"PHT2" else 0) & 0xFFFFFFFF
            if expected_crc != rec_crc:
                raise ValueError(f"unit {d.unit_id} record {record_idx} CRC32 mismatch")
            offset += rec_len
            record_idx += 1
        if offset != d.full_size:
            raise ValueError(f"unit {d.unit_id} parsed length {offset} != full_size {d.full_size}")
        checked += 1
    return checked


def migrate_asset(
    source: Path,
    output: Path,
    *,
    target_commit: str = ARCHIVE_COMMIT,
    verify_headers: bool = True,
) -> dict[str, Any]:
    """Migrate a verified Ordered VOD asset to `target_commit` without modifying `units.bin`."""
    asset = VideoAsset.load(source)
    old_codec = asset.hello.codec
    _check_migratable_codec(old_codec, target_commit)

    verified_units = 0
    if verify_headers and old_codec.backend in ("pht_ld", "pht_hts"):
        verified_units = _verify_pht_unit_containers(asset)

    new_codec = replace(old_codec, upstream_commit=target_commit)
    new_hello = replace(asset.hello, codec=new_codec)
    new_effective = json.loads(json.dumps(asset.metadata["effective_config"]))
    new_effective["codec"] = asdict(new_codec)
    new_cache_key = cache_key(new_effective)

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".migrate-", dir=output) as scratch:
        stage = Path(scratch)
        shutil.copy2(source / "units.bin", stage / "units.bin")
        payload_digest = sha256(stage / "units.bin")
        if payload_digest != asset.metadata["payload_sha256"]:
            raise RuntimeError("copied units.bin SHA256 mismatch")

        hello_bytes = write_hello(new_hello)
        (stage / "hello.bin").write_bytes(hello_bytes)
        hello_digest = sha256(stage / "hello.bin")

        new_meta = json.loads(json.dumps(asset.metadata))
        new_meta.update(
            schema=ASSET_SCHEMA,
            effective_config=new_effective,
            cache_key=new_cache_key,
            hello_sha256=hello_digest,
            payload_sha256=payload_digest,
            storage_bytes=(stage / "units.bin").stat().st_size + (stage / "hello.bin").stat().st_size,
            migrated_from={
                "upstream_commit": old_codec.upstream_commit,
                "hello_sha256": asset.metadata["hello_sha256"],
                "cache_key": asset.metadata["cache_key"],
            },
        )
        write_json(stage / "asset.json", new_meta)
        for name in ("units.bin", "hello.bin", "asset.json"):
            (stage / name).replace(output / name)

    reloaded = VideoAsset.load(output)
    assert reloaded.hello.codec == new_codec
    assert reloaded.metadata["payload_sha256"] == asset.metadata["payload_sha256"]
    return {
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "backend": new_codec.backend,
        "variant": new_codec.variant,
        "from_commit": old_codec.upstream_commit,
        "to_commit": target_commit,
        "units": len(reloaded.units),
        "verified_pht_units": verified_units,
        "payload_sha256": payload_digest,
        "payload_byte_identical": True,
        "new_cache_key": new_cache_key,
    }


def migrate_stage_prior(
    source: Path,
    output: Path,
    *,
    target_commit: str = ARCHIVE_COMMIT,
) -> dict[str, Any]:
    """Migrate a frozen Calibration `stage-prior.json` manifest to `target_commit`."""
    doc = read_json(source)
    codec_dict = dict(doc["codec"])
    codec_dict["weights_sha256"] = tuple(codec_dict["weights_sha256"])
    old_codec = CodecIdentity(**codec_dict)
    _check_migratable_codec(old_codec, target_commit)
    new_codec = replace(old_codec, upstream_commit=target_commit)
    updated = json.loads(json.dumps(doc))
    updated["codec"] = asdict(new_codec)
    updated["migrated_from"] = {
        "upstream_commit": old_codec.upstream_commit,
        "source_sha256": sha256(source),
    }
    write_json(output, updated)
    return {
        "source": str(source.resolve()),
        "output": str(output.resolve()),
        "from_commit": old_codec.upstream_commit,
        "to_commit": target_commit,
        "rows": len(updated["rows"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source VOD asset directory")
    parser.add_argument("--output", type=Path, required=True, help="Migrated VOD asset directory")
    parser.add_argument("--target-commit", default=ARCHIVE_COMMIT)
    parser.add_argument("--skip-header-check", action="store_true")
    parser.add_argument("--prior", type=Path, help="Optional stage-prior.json to migrate")
    parser.add_argument("--prior-output", type=Path, help="Destination path for migrated stage-prior.json")
    args = parser.parse_args()

    result = migrate_asset(
        args.input,
        args.output,
        target_commit=args.target_commit,
        verify_headers=not args.skip_header_check,
    )
    if args.prior is not None:
        if args.prior_output is None:
            parser.error("--prior requires --prior-output")
        result["prior"] = migrate_stage_prior(args.prior, args.prior_output, target_commit=args.target_commit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
