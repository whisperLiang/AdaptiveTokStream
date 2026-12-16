"""Unit tests for SF-AdapTok Live catch-up, DecodeServiceTracker, and dual-resource scheduling."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    PrefixPoint,
    UnitDescriptor,
)
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.estimator import StagePriorEstimator
from adaptivetokstream.playback import DecodeServiceTracker, Playback
from adaptivetokstream.protocol import Hello, ProgressivePacket
from adaptivetokstream.scheduler import AdaptiveScheduler, Policy, SendState, UnitView
from adaptivetokstream.streaming import StreamSender


def _sf_identity() -> CodecIdentity:
    return CodecIdentity("sf_adaptok", "adaptive", "8" * 40, ("a" * 64,), "sft1-adaptive-l7-r1")


def _sf_caps() -> CodecCapabilities:
    return CodecCapabilities(4, 7, reference_stage=1, intra_frames_per_unit=4, intra_layers=7)


def _sf_prior() -> StagePriorEstimator:
    rows = []
    rates = [900.0, 1800.0, 3600.0, 7200.0, 14400.0, 28800.0, 43000.0]
    quals = [21.0, 23.0, 25.0, 27.5, 30.0, 32.0, 33.5]
    decs = [80.0, 82.0, 84.0, 88.0, 92.0, 105.0, 110.0]
    for intra in (True, False):
        for st in range(1, 8):
            rows.append({
                "intra": intra,
                "qp": None,
                "stage": st,
                "quality": quals[st - 1],
                "decode_ms": decs[st - 1],
                "wire_bytes_per_frame": rates[st - 1],
                "units": 4,
                "frames": 16,
            })
    return StagePriorEstimator(rows)


def _sf_unit(uid: int, first_frame: int, *, intra: bool = False) -> UnitDescriptor:
    pts = tuple((first_frame + i) * 33_333 for i in range(4))
    sizes = [3600, 7200, 14400, 28800, 57600, 115200, 172000]
    prefixes = tuple(PrefixPoint(i + 1, sz, 20 * (i + 1)) for i, sz in enumerate(sizes))
    from adaptivetokstream.backends.contracts import ReferenceDependency

    dep = None if intra else ReferenceDependency(uid - 4, 0)
    return UnitDescriptor(
        unit_id=uid,
        frame_ids=tuple(range(first_frame, first_frame + 4)),
        pts_us=pts,
        width=1920,
        height=1080,
        codec=_sf_identity(),
        prefixes=prefixes,
        qp=None,
        reference_version=0,
        reference_stage=1,
        is_intra=intra,
        dependency=dep,
    )


def test_decode_service_tracker_separates_commit_and_stage_renders() -> None:
    tr = DecodeServiceTracker()
    assert not tr.has_render_samples()
    tr.record(1, render=False, elapsed_ms=3.0)
    assert not tr.has_render_samples()
    assert tr.commit_ms() == 3.0
    for ms in (70.0, 75.0, 80.0, 120.0):
        tr.record(1, render=True, elapsed_ms=ms)
    for ms in (95.0, 100.0, 105.0):
        tr.record(5, render=True, elapsed_ms=ms)
    assert tr.has_render_samples()
    assert tr.render_ms(1, p95=False) <= 80.0
    assert tr.render_ms(1, p95=True) >= 100.0
    assert tr.render_ms(5, p95=False) == 100.0


def test_live_single_stream_enables_catch_up_and_stage_a_cap() -> None:
    caps = _sf_caps()
    pts = tuple(i * 33_333 for i in range(60))
    hello = Hello(1, _sf_identity(), caps, 1920, 1080, Fraction(30), pts, "live", 500)
    prior = _sf_prior()
    sched = AdaptiveScheduler(Policy.PREFIX_ONLY, prior, prior, vod=False)
    cfg = Config(network=NetworkConfig(rtt_ms=25.0), streaming=StreamingConfig(mode="live", delay_ms=500, policy="prefix_only", live_catch_up=True))
    tx = StreamSender(hello, cfg, sched)
    # Single-stream (qp_candidates=()) stateful codec must enable intra recovery catch-up
    assert tx._intra_prior is not None
    assert tx._refresh_prior is not None
    # Without certified fast Stage-B encode_ms, Live must cap to Stage-A (max_stage=5)
    assert tx.choose_live_max_stage(0, 4, intra=True, now=0.1, available=0.1) == 5


def test_playback_live_dead_frame_downgrades_to_commit_only_and_logs_split_queue() -> None:
    caps = _sf_caps()
    pts = tuple(i * 33_333 for i in range(24))
    hello = Hello(1, _sf_identity(), caps, 1920, 1080, Fraction(30), pts, "live", 500)

    class StubDecoder:
        def decode_fragment(self, d, offset, payload, stage, *, render=True, host_output=None):
            _ = (offset, payload, host_output)
            return DecodeResult(d.unit_id, stage, "frames" if render else None, True, DecodeCost(120.0 if render else 3.0))

        def retire(self, unit_id):
            _ = unit_id

        def reset(self):
            pass

        def close(self):
            pass

    rx = ProgressiveReceiver(StubDecoder(), _sf_identity(), caps)
    play = Playback(hello, rx, lazy_render_lead_s=0.25)
    # Seed render time tracker with 120 ms renders
    for _ in range(4):
        play.service_tracker.record(1, render=True, elapsed_ms=120.0)
    u0 = _sf_unit(0, 0, intra=True)
    play.begin_unit(u0)
    play.receive(ProgressivePacket(1, 0, 0, b"\x00" * 3600), now=0.58)
    # Last frame due is 0.50 + 0.10 = 0.60s; at now=0.58s a 120ms render cannot finish -> commit_only!
    job = play.decode_ready(now=0.58)
    assert job is not None and not job.render
    ev = play.events[-1]
    assert ev["kind"] == "DECODE_START"
    assert "lazy_hold_ms" in ev and "gpu_busy_queue_ms" in ev
    # After commit_only finishes on an infeasible chunk, next_wakeup(now) must NOT be masked by a past lazy time
    res = job.run(rx.decoder)
    play.decoded(job, res, now=0.583)
    assert play.next_wakeup(0.583) == play._display_wakeup()


def test_scheduler_incremental_gpu_cost_distinguishes_rerender_vs_replace() -> None:
    prior = _sf_prior()
    sched = AdaptiveScheduler(Policy.VOD_WATERFILL, prior, prior, vod=True, lazy_render_lead_s=1.0)
    u0 = _sf_unit(0, 0, intra=True)
    state = SendState(now=1.0, available=1.0, decoder_available=1.0, goodput=500_000.0, one_way=0.02, observed_decode_ms=90.0)

    # Case 1: unrendered queued S2 -> upgrading to S3 replaces planned render (small delta)
    v_unrendered = UnitView(u0, queued_offset=u0.end_offset(2), acked_offset=u0.end_offset(2),
                            decoded_stage=1, deadline=5.0, reference_needed=False)
    delta_replace, is_rr1 = sched._incremental_gpu_cost_s(v_unrendered, 2, 3, state, freeze_lead_s=1.1)
    assert not is_rr1 and 0.0 <= delta_replace < 0.03

    # Case 2: already rendered at S2 -> upgrading to S3 triggers full S3 re-render cost!
    v_rendered = UnitView(u0, queued_offset=u0.end_offset(2), acked_offset=u0.end_offset(2),
                          decoded_stage=2, deadline=5.0, reference_needed=False)
    delta_rerender, is_rr2 = sched._incremental_gpu_cost_s(v_rendered, 2, 3, state, freeze_lead_s=1.1)
    assert is_rr2 and delta_rerender >= 0.07

    # Case 3: past freeze window -> disallowed
    v_expired = UnitView(u0, queued_offset=u0.end_offset(2), acked_offset=u0.end_offset(2),
                         decoded_stage=1, deadline=1.5, reference_needed=False)
    delta_exp, _ = sched._incremental_gpu_cost_s(v_expired, 2, 3, state, freeze_lead_s=1.1)
    assert delta_exp == float("inf")
