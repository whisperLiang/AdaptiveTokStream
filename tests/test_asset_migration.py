"""Tests for explicit offline migration of pre-encoded Ordered VOD assets."""

from __future__ import annotations

from pathlib import Path

import pytest

from adaptivetokstream.asset import VideoAsset
from adaptivetokstream.backends.upstream import ORDERED
from scripts.migrate_ordered_asset import migrate_asset

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PHT_ASSET = REPO_ROOT / "results/portable/compatibility/representative_bitstreams/h100-pht_ld"
SAMPLE_NATIVE_ASSET = REPO_ROOT / "results/portable/compatibility/representative_bitstreams/h100-native_ld"


def test_migrate_ordered_pht_asset_preserves_payload_and_updates_commit(tmp_path: Path) -> None:
    if not SAMPLE_PHT_ASSET.is_dir():
        pytest.skip("representative PHT asset fixture absent")
    dst = tmp_path / "migrated-pht-ld"
    report = migrate_asset(SAMPLE_PHT_ASSET, dst)
    assert report["payload_byte_identical"] is True
    assert report["to_commit"] == ORDERED
    assert report["verified_pht_units"] == report["units"]

    old_asset = VideoAsset.load(SAMPLE_PHT_ASSET)
    new_asset = VideoAsset.load(dst)
    assert new_asset.hello.codec.upstream_commit == ORDERED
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
