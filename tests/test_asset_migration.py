"""Tests for explicit offline migration of pre-encoded Ordered VOD assets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.upstream import PHT_TOK
from scripts.migrate_ordered_asset import ARCHIVE_COMMIT, migrate_asset, migrate_stage_prior

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PHT_ASSET = REPO_ROOT / "results/portable/compatibility/representative_bitstreams/h100-pht_ld"
SAMPLE_NATIVE_ASSET = REPO_ROOT / "results/portable/compatibility/representative_bitstreams/h100-native_ld"


def test_migrate_prior_refuses_retrained_upstream_commit(tmp_path: Path) -> None:
    source = tmp_path / "prior.json"
    output = tmp_path / "migrated.json"
    source.write_text(json.dumps({"codec": {
        "backend": "pht_ld", "variant": "a3",
        "upstream_commit": "cb7104dd50f457f0d6c19cf9fb2d83270fcdac62",
        "weights_sha256": ["1" * 64, "2" * 64],
        "bitstream_config": "pht2-l8-r5-s0.12",
    }, "rows": []}))

    with pytest.raises(ValueError, match="unaudited Ordered target"):
        migrate_stage_prior(source, output, target_commit=PHT_TOK)
    assert not output.exists()


def test_migrate_ordered_pht_asset_preserves_payload_and_updates_commit(tmp_path: Path) -> None:
    if not SAMPLE_PHT_ASSET.is_dir():
        pytest.skip("representative PHT asset fixture absent")
    dst = tmp_path / "migrated-pht-ld"
    report = migrate_asset(SAMPLE_PHT_ASSET, dst)
    assert report["payload_byte_identical"] is True
    assert report["to_commit"] == ARCHIVE_COMMIT
    assert report["verified_pht_units"] == report["units"]

    old_asset = VideoAsset.load(SAMPLE_PHT_ASSET)
    new_asset = VideoAsset.load(dst)
    assert new_asset.hello.codec.upstream_commit == ARCHIVE_COMMIT
    assert new_asset.hello.codec.weights_sha256 == old_asset.hello.codec.weights_sha256
    assert new_asset.hello.codec.bitstream_config == old_asset.hello.codec.bitstream_config
    assert (dst / "units.bin").read_bytes() == (SAMPLE_PHT_ASSET / "units.bin").read_bytes()
    assert new_asset.metadata["migrated_from"]["upstream_commit"] == old_asset.hello.codec.upstream_commit

    with pytest.raises(ValueError, match="already pinned"):
        migrate_asset(dst, tmp_path / "second")


def test_migrate_rejects_official_native_asset(tmp_path: Path) -> None:
    if not SAMPLE_NATIVE_ASSET.is_dir():
        pytest.skip("representative native asset fixture absent")
    with pytest.raises(ValueError, match="not an Ordered-pinned codec"):
        migrate_asset(SAMPLE_NATIVE_ASSET, tmp_path / "bad")
