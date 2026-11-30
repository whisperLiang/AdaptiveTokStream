from fractions import Fraction

import av
import numpy as np

from adaptivetokstream.media import FrameAssembler, prepare_video, read_prepared, write_video


def test_pts_frame_count_and_native_window_tail(tmp_path, fake_backend):
    frames = np.arange(17, dtype=np.uint8)[:, None, None, None] + np.zeros((17, 24, 32, 3), np.uint8)
    stamps = [23_000 + 33_333 * i for i in range(len(frames))]
    path = tmp_path / "source.nut"
    write_video(path, frames, stamps, Fraction(30))
    prepared = tmp_path / "prepared"
    meta = prepare_video(path, prepared)
    source = read_prepared(prepared)
    assert meta["width"] == 32 and meta["height"] == 24
    assert source.pts_us == tuple(stamps)
    np.testing.assert_array_equal(source.frames, frames.transpose(0, 3, 1, 2))
    queue = FrameAssembler(source, fake_backend(16).capabilities, 0)
    assert queue.take(15) is None
    first, _ = queue.take(16)
    end, _ = queue.take(17)
    assert first.frame_ids == tuple(range(16)) and end.frame_ids == (16,)
    assert end.pts_us == (stamps[-1],)
    assert queue.take(17) is None
    with av.open(str(path)) as c:
        assert sum(1 for _ in c.decode(video=0)) == 17


def test_fps_override_and_offset_preserve_original_samples(tmp_path):
    frames = np.zeros((3, 12, 16, 3), np.uint8)
    path = tmp_path / "source.nut"
    write_video(path, frames, [0, 41_000, 81_000], Fraction(25))
    meta = prepare_video(path, tmp_path / "prepared", 2, "20", start=1)
    assert meta["source_pts_us"] == [41_000, 81_000]
    assert meta["pts_us"] == [41_000, 91_000]


def test_audited_test_split_is_rejected_before_opening_pixel_storage(tmp_path):
    import pytest

    (tmp_path / "video.json").write_text('{"split": "test"}')
    with pytest.raises(PermissionError, match="sealed"):
        read_prepared(tmp_path)
