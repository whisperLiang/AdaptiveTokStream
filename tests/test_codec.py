"""Accessible packet behavior stays identical after replacing the fixture backend."""

import pytest

from adaptivetokstream.asset import VideoAsset, encode_video
from adaptivetokstream.buffer import ProgressiveReceiver


def test_asset_cache_and_strict_independent_prefixes(tmp_path, prepared, fake_backend):
    codec = fake_backend(8)
    path = tmp_path / "asset"
    asset = encode_video(prepared, codec, path, qp=None, gop_frames=0, effective={"trial": 1})
    assert [p.descriptor.valid_frames for p in asset.units] == [8, 8, 3]
    assert len(asset.units) == 3
    assert (path / "units.bin").stat().st_size == 18
    replay = encode_video(prepared, codec, path, qp=None, gop_frames=0, effective={"trial": 1})
    assert replay.metadata == asset.metadata
    with pytest.raises(ValueError, match="identity"):
        encode_video(prepared, codec, path, qp=None, gop_frames=0, effective={"trial": 2})
    for u in replay:
        receiver = ProgressiveReceiver(codec.create_decoder(), codec.identity, codec.capabilities)
        receiver.begin_unit(u.descriptor)
        receiver.append_bytes(u.descriptor.unit_id, 0, u.prefix(1))
        with pytest.raises(ValueError, match="prefix"):
            receiver.decode(u.descriptor.unit_id, 2)
        r = receiver.decode(u.descriptor.unit_id, 1)
        assert r.frames.shape == (u.descriptor.valid_frames, 3, 12, 16)
        assert r.frames[0, 0, 0, 0] == u.descriptor.frame_ids[0] + 1


def test_truncated_or_replaced_asset_fails_integrity_check(tmp_path, prepared, fake_backend):
    asset = encode_video(prepared, fake_backend(), tmp_path, qp=None, gop_frames=0, effective={})
    raw = tmp_path / "units.bin"
    content = raw.read_bytes()
    raw.write_bytes(content[:-1])
    with pytest.raises(ValueError, match="index"):
        VideoAsset.load(asset.path)
    raw.write_bytes(b"?" + content[1:])
    with pytest.raises(ValueError, match="integrity"):
        VideoAsset.load(asset.path)
