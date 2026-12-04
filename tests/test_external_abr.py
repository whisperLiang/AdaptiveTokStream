"""Unit tests for external VOD ABR baseline simulators (B1-B4)."""

from adaptivetokstream.network import BandwidthTrace
from benchmarks.baselines.abr import SegmentManifest, SegmentRep, simulate_vod_abr


def _synthetic_segments(count: int = 8) -> list[SegmentManifest]:
    reps = (
        SegmentRep(0, 100_000, 26.0, 0.25, 0.14, 0.85, 0.55),
        SegmentRep(1, 250_000, 30.0, 0.16, 0.09, 0.92, 0.78),
        SegmentRep(2, 600_000, 34.0, 0.09, 0.05, 0.96, 0.95),
    )
    return [SegmentManifest(i, 1.0, 30, reps) for i in range(count)]


def test_vod_abr_strategies_complete_deterministically():
    segs = _synthetic_segments(10)
    trace = BandwidthTrace((0.0, 4.0, 8.0), (1.2, 6.0, 2.0))
    for strategy in ("bola", "bola_fs", "pensieve_mpc", "grad"):
        out = simulate_vod_abr(segs, trace, strategy=strategy, layered_delta=(strategy == "grad"))
        assert out["frames"] == 300
        assert out["segments"] == 10
        assert out["forward_bytes"] > 0
        assert 26.0 <= out["actual_displayed_quality"]["pooled_psnr"] <= 34.0
        assert out["playback_fps"] > 0.0
