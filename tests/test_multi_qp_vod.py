"""Unit tests for watermark-protected single-session VOD, demand pacing, and Multi-QP GOP ladders."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from adaptivetokstream.asset import encode_video, encode_video_ladder
from adaptivetokstream.backends.contracts import (
    CodecCapabilities,
    CodecIdentity,
    DecodeCost,
    DecodeResult,
    PrefixPoint,
    ReferenceDependency,
    make_unit,
)
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.media import PreparedVideo
from adaptivetokstream.network import BandwidthTrace
from adaptivetokstream.simulator import simulate


class _SingleSessionEndpoint:
    def __init__(self, backend):
        self.backend = backend
        self.version = 0
        self.last_id = -1
        self.active_uid: int | None = None
        self.active_stage = 0

    def encode(self, frames, *, qp=None, force_intra=False):
        intra = force_intra or self.last_id < 0
        parent = None if intra else ReferenceDependency(self.last_id, self.version)
        if intra and self.last_id >= 0:
            self.version += 1
        uid = self.last_id + 1
        self.last_id = uid
        qp_val = 48 if qp is None else int(qp)
        if intra:
            payload = bytes([qp_val] * (200 * qp_val // 16))
            points = (PrefixPoint(1, len(payload)),)
            return make_unit(
                frames, self.backend.identity, payload, points,
                qp=qp_val, parent=None, reference_stage=1, reference_version=self.version,
            )
        # Scale byte sizes strongly with QP so high QP needs broadband and low QP fits weak links.
        scale = {16: 64, 32: 200, 48: 1000, 63: 4000}[qp_val]
        points = (PrefixPoint(1, scale), PrefixPoint(2, 2 * scale), PrefixPoint(3, 4 * scale))
        payload = bytes([qp_val] * (4 * scale))
        return make_unit(
            frames, self.backend.identity, payload, points,
            qp=qp_val, parent=parent, reference_stage=2, reference_version=self.version,
        )

    def decode_fragment(self, descriptor, offset, payload, stage, *, render=True):
        if offset == 0:
            self.active_uid = descriptor.unit_id
            self.active_stage = 0
        elif self.active_uid != descriptor.unit_id:
            raise AssertionError(f"decoded superseded single-session unit {descriptor.unit_id}")
        self.active_stage = stage
        ref_committed = stage >= descriptor.reference_stage
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        pixels = np.full(shape, (descriptor.qp or 0) + stage, dtype=np.uint8) if render else None
        return DecodeResult(descriptor.unit_id, stage, pixels, ref_committed, DecodeCost(2.0))

    def retire(self, _unit_id):
        pass

    def reset(self):
        self.version = 0
        self.last_id = -1
        self.active_uid = None
        self.active_stage = 0

    def close(self):
        pass


@dataclass
class _FakePHTLikeBackend:
    def __init__(self):
        self._caps = CodecCapabilities(
            frames_per_unit=1,
            layers=3,
            reference_stage=2,
            qp_candidates=(16, 32, 48, 63),
            incremental_entropy_decode=True,
            max_active_decode_sessions=1,
            intra_frames_per_unit=1,
            intra_layers=1,
        )
        self._ident = CodecIdentity(
            "pht_ld", "fp16", "0" * 40, ("a" * 64, "b" * 64), "test-pht-ld"
        )

    @property
    def capabilities(self):
        return self._caps

    @property
    def identity(self):
        return self._ident

    def create_encoder(self):
        return _SingleSessionEndpoint(self)

    def create_decoder(self, *, isolated=False):
        return _SingleSessionEndpoint(self)


def _long_prepared(count: int = 90) -> PreparedVideo:
    rgb = np.zeros((count, 3, 16, 16), dtype=np.uint8)
    pts = tuple(round(i * 1_000_000 / 30) for i in range(count))
    return PreparedVideo(Path("."), rgb, pts, Fraction(30), {"frames_sha256": "d" * 64})


def test_single_session_lazy_render_and_demand_unit_pacing(tmp_path):
    backend = _FakePHTLikeBackend()
    video = _long_prepared(45)
    asset = encode_video(video, backend, tmp_path / "asset", qp=48, gop_frames=65, effective={})
    # Link ~0.35 Mbps is below full-stage 4*1000*8*30/1e6 = 0.96 Mbps, forcing stops at Ref Stage 2 (0.48 Mbps).
    trace = BandwidthTrace([0.0, 20.0], [0.49, 0.49])
    cfg = Config(
        network=NetworkConfig(rtt_ms=20.0, initial_estimate_mbps=0.5),
        streaming=StreamingConfig(
            mode="vod",
            policy="vod_waterfill",
            delay_ms=1000,
            buffer_max_s=8.0,
            vod_safe_buffer_s=4.0,
        ),
    )
    report = simulate(cfg, backend, tmp_path / "out", asset_path=asset.path, trace=trace)
    assert report["frame_drops"] == 0
    assert report["late_enhancement_bytes"] == 0
    assert report["scheduler"]["qp_calls"] == 0

    # Demand-driven UNIT announcement must interleave UNIT and DATA rather than flooding all headers at t=0.
    data_events = [e for e in report["sender_events"] if e["kind"] == "PACKET_ENQUEUED"]
    assert data_events[0]["time"] < 0.15

    # Verify early-stopped Stage 2 units (stage < full_stage=3) render cleanly without supersession stall.
    p_stages = [row["stage"] for row in report["playback"][1:]]
    assert any(stg == 2 for stg in p_stages)


def test_multi_qp_vod_ladder_adapts_across_bandwidth_drop_and_recovery(tmp_path):
    backend = _FakePHTLikeBackend()
    video = _long_prepared(90)
    ladder = encode_video_ladder(video, backend, tmp_path / "ladder", gop_frames=30, effective={})
    assert ladder.num_gops == 3
    assert ladder.qps == (16, 32, 48, 63)

    # Strong start ([0, 0.8)=8M) -> severe dip ([0.8, 3.8)=0.25M) -> broadband recovery ([3.8, 20.0)=8M).
    trace = BandwidthTrace([0.0, 0.8, 3.8, 20.0], [8.0, 8.0, 0.25, 8.0])
    cfg = Config(
        network=NetworkConfig(rtt_ms=20.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(
            mode="vod",
            policy="vod_waterfill",
            delay_ms=1000,
            buffer_max_s=8.0,
            vod_safe_buffer_s=3.0,
        ),
    )
    report = simulate(cfg, backend, tmp_path / "out_ladder", trace=trace, asset_ladder=ladder)
    assert report["frame_drops"] == 0
    assert report["late_enhancement_bytes"] == 0

    gop_events = [e for e in report["sender_events"] if e["kind"] == "VOD_GOP_QP_SELECTED"]
    assert len(gop_events) == 3
    assert report["scheduler"]["qp_calls"] == 3

    selected_qps = [e["qp"] for e in gop_events]
    playback_qps = sorted({row["qp"] for row in report["playback"]})
    assert len(set(selected_qps)) >= 2
    assert len(playback_qps) >= 2
    # During dip / low buffer, QP must step down relative to initial high-BW selection.
    assert min(selected_qps) < max(selected_qps)


class _MultiSessionSFLikeEndpoint:
    def __init__(self, backend):
        self.backend = backend
        self.last_id = -1

    def encode(self, frames, *, qp=None, force_intra=False):
        uid = self.last_id + 1
        self.last_id = uid
        sizes = (1600, 3200, 6400, 12800, 25600, 51200, 80000)
        points = tuple(PrefixPoint(i + 1, sz) for i, sz in enumerate(sizes))
        return make_unit(
            frames, self.backend.identity, bytes([7] * sizes[-1]), points,
            qp=None, parent=None, reference_stage=1, reference_version=uid,
        )

    def decode_fragment(self, descriptor, offset, payload, stage, *, render=True):
        if not render:
            return DecodeResult(descriptor.unit_id, stage, None, stage >= 1, DecodeCost(5.0))
        decode_ms = {1: 105.0, 2: 110.0, 3: 115.0, 4: 122.0, 5: 130.0, 6: 162.0, 7: 165.0}[stage]
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        pixels = np.full(shape, stage, dtype=np.uint8) if render else None
        return DecodeResult(descriptor.unit_id, stage, pixels, stage >= 1, DecodeCost(decode_ms))

    def retire(self, _unit_id):
        pass

    def reset(self):
        self.last_id = -1

    def close(self):
        pass


@dataclass
class _FakeSFLikeBackend:
    def __init__(self):
        self._caps = CodecCapabilities(
            frames_per_unit=4,
            layers=7,
            reference_stage=1,
            qp_candidates=(),
            incremental_entropy_decode=False,
            max_active_decode_sessions=8,
            intra_frames_per_unit=4,
            intra_layers=7,
        )
        self._ident = CodecIdentity(
            "sf_adaptok", "adaptive", "0" * 40, ("c" * 64,), "test-sf"
        )

    @property
    def capabilities(self):
        return self._caps

    @property
    def identity(self):
        return self._ident

    def create_encoder(self):
        return _MultiSessionSFLikeEndpoint(self)

    def create_decoder(self, *, isolated=False):
        return _MultiSessionSFLikeEndpoint(self)


def test_multi_session_vod_waterfill_prevents_redecode_and_gpu_overload(tmp_path):
    import json
    from dataclasses import asdict

    backend = _FakeSFLikeBackend()
    video = _long_prepared(120)
    asset = encode_video(video, backend, tmp_path / "sf_asset", qp=None, gop_frames=120, effective={})

    rows = []
    sizes = (1600, 3200, 6400, 12800, 25600, 51200, 80000)
    dec_ms = (105.0, 110.0, 115.0, 122.0, 130.0, 162.0, 165.0)
    for intra in (True, False):
        for idx, (sz, ms) in enumerate(zip(sizes, dec_ms), start=1):
            rows.append({
                "intra": intra,
                "qp": None,
                "stage": idx,
                "quality": 20.0 + 1.3 * idx,
                "decode_ms": ms,
                "wire_bytes_per_frame": sz / 4.0,
                "units": 1,
                "frames": 4,
            })
    prior_path = tmp_path / "prior.json"
    prior_path.write_text(json.dumps({
        "cohort": "calibration",
        "codec": asdict(backend.identity),
        "rows": rows,
    }))

    # 3.5 Mbps link: Stage 7 (4.8 Mbps) + 165 ms (>133 ms/unit) would overload both link and GPU if uncapped.
    trace = BandwidthTrace([0.0, 20.0], [3.5, 3.5])
    cfg = Config(
        network=NetworkConfig(rtt_ms=40.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(
            mode="vod",
            policy="vod_waterfill",
            delay_ms=2000,
            buffer_max_s=16.0,
            vod_safe_buffer_s=4.0,
        ),
    )
    report = simulate(cfg, backend, tmp_path / "out_sf", asset_path=asset.path,
                      prior_path=prior_path, trace=trace)
    assert report["frame_drops"] == 0
    assert report["late_enhancement_bytes"] == 0
    assert report["stall_seconds"] == 0.0

    renders_per_unit = {}
    for ev in report["events"]:
        if ev["kind"] == "DECODE_START" and ev.get("render", True):
            renders_per_unit[ev["unit"]] = renders_per_unit.get(ev["unit"], 0) + 1
    assert renders_per_unit and max(renders_per_unit.values()) == 1


def test_ladder_manifest_legacy_load_and_single_asset_dispatch(tmp_path):
    from adaptivetokstream.asset import VideoAsset, VideoAssetLadder, load_vod_asset

    backend = _FakePHTLikeBackend()
    video = _long_prepared(60)
    ladder = encode_video_ladder(video, backend, tmp_path / "ladder", gop_frames=30, effective={})
    assert (tmp_path / "ladder" / "ladder.json").is_file()

    a, loaded_ladder = load_vod_asset(tmp_path / "ladder")
    assert a is None and loaded_ladder is not None
    assert loaded_ladder.cache_key == ladder.cache_key
    assert loaded_ladder.qps == (16, 32, 48, 63)

    # Legacy ladder directory without ladder.json must also load cleanly.
    (tmp_path / "ladder" / "ladder.json").unlink()
    legacy = VideoAssetLadder.load(tmp_path / "ladder")
    assert legacy.cache_key == ladder.cache_key

    single_asset, single_ladder = load_vod_asset(tmp_path / "ladder" / "qp32")
    assert single_ladder is None and isinstance(single_asset, VideoAsset)


def test_multi_qp_offline_rd_estimator_distinguishes_qps(tmp_path):
    import json

    from adaptivetokstream.estimator import OfflineRDEstimator, StagePriorEstimator
    from adaptivetokstream.profiling import profile_codec_ladder

    backend = _FakePHTLikeBackend()
    video = _long_prepared(30)
    ladder = encode_video_ladder(video, backend, tmp_path / "ladder", gop_frames=30, effective={})

    class _ConstantMetrics:
        batch_size = 4

        def compare_prefixes(self, source, recons):
            # Vary quality by reconstructed pixel value (which encodes qp + stage in _SingleSessionEndpoint).
            out = []
            for rec in recons:
                val = float(rec[:, 0, 0, 0].mean())
                out.append([
                    {"mse": 1.0 / max(1.0, val), "psnr": val}
                    for _ in range(len(source))
                ])
            return out

    rd = profile_codec_ladder(
        ladder, video, backend, tmp_path / "rd",
        device="cpu", perceptual=False, metrics=_ConstantMetrics(),
    )
    assert rd["asset_key"] == ladder.cache_key
    assert rd["qps"] == [16, 32, 48, 63]
    assert (tmp_path / "rd" / "curve.csv").is_file()

    est = OfflineRDEstimator.load(
        StagePriorEstimator(), tmp_path / "rd" / "rd.json",
        codec=backend.identity, asset_key=ladder.cache_key,
    )
    d16 = ladder.gop_units(0, 16)[1].descriptor
    d63 = ladder.gop_units(0, 63)[1].descriptor
    assert d16.unit_id == d63.unit_id
    q16 = est.estimate(d16, 2, content=True).utility
    q63 = est.estimate(d63, 2, content=True).utility
    assert q16 != q63
    assert json.loads((tmp_path / "rd" / "rd.json").read_bytes())["asset_key"] == ladder.cache_key


def test_vod_ladder_policy_and_fixed_qp_overrides(tmp_path):
    backend = _FakePHTLikeBackend()
    video = _long_prepared(90)
    ladder = encode_video_ladder(video, backend, tmp_path / "ladder", gop_frames=30, effective={})
    trace = BandwidthTrace([0.0, 0.8, 3.8, 20.0], [8.0, 8.0, 0.25, 8.0])

    # fixed and prefix_only keep constant default QP on a ladder.
    for policy in ("fixed", "prefix_only"):
        cfg = Config(
            network=NetworkConfig(rtt_ms=20.0, initial_estimate_mbps=3.0),
            streaming=StreamingConfig(
                mode="vod", policy=policy, delay_ms=1000, buffer_max_s=8.0, vod_safe_buffer_s=3.0,
            ),
        )
        rep = simulate(cfg, backend, tmp_path / f"out_{policy}", trace=trace, asset_path=ladder.path)
        qps = [e["qp"] for e in rep["sender_events"] if e["kind"] == "VOD_GOP_QP_SELECTED"]
        assert qps == [32, 32, 32]

    # Explicit --qp pins the selected GOP QP even under vod_waterfill.
    cfg_pin = Config(
        network=NetworkConfig(rtt_ms=20.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(
            mode="vod", policy="vod_waterfill", qp=48, delay_ms=1000, buffer_max_s=8.0, vod_safe_buffer_s=3.0,
        ),
    )
    rep_pin = simulate(cfg_pin, backend, tmp_path / "out_pin", trace=trace, asset_path=ladder.path)
    assert [e["qp"] for e in rep_pin["sender_events"] if e["kind"] == "VOD_GOP_QP_SELECTED"] == [48, 48, 48]

    # Adaptive policies (joint) dynamically switch QPs across GOPs when bandwidth drops at t=0.35s.
    trace_joint = BandwidthTrace([0.0, 0.35, 3.8, 20.0], [8.0, 8.0, 0.25, 8.0])
    cfg_joint = Config(
        network=NetworkConfig(rtt_ms=20.0, initial_estimate_mbps=3.0),
        streaming=StreamingConfig(
            mode="vod", policy="joint", delay_ms=1000, buffer_max_s=8.0, vod_safe_buffer_s=3.0,
        ),
    )
    rep_joint = simulate(cfg_joint, backend, tmp_path / "out_joint", trace=trace_joint, asset_path=ladder.path)
    joint_qps = [e["qp"] for e in rep_joint["sender_events"] if e["kind"] == "VOD_GOP_QP_SELECTED"]
    assert len(set(joint_qps)) >= 2


def test_persistent_tcp_multi_qp_vod_ladder(tmp_path):
    import socket
    from concurrent.futures import ThreadPoolExecutor

    from adaptivetokstream.buffer import ProgressiveReceiver
    from adaptivetokstream.estimator import StagePriorEstimator
    from adaptivetokstream.protocol import read_hello
    from adaptivetokstream.scheduler import AdaptiveScheduler, Policy
    from adaptivetokstream.socket_runtime import (
        Channel,
        ReceiverRuntime,
        SenderRuntime,
        _wait_hello,
    )
    from adaptivetokstream.streaming import StreamSender

    backend = _FakePHTLikeBackend()
    video = _long_prepared(90)
    ladder = encode_video_ladder(video, backend, tmp_path / "ladder", gop_frames=30, effective={})
    trace_file = tmp_path / "trace.txt"
    trace_file.write_text("0.0 8.0\n0.8 0.25\n3.8 8.0\n20.0 8.0\n")

    cfg = Config(
        network=NetworkConfig(rtt_ms=10.0, initial_estimate_mbps=3.0, trace_path=trace_file),
        streaming=StreamingConfig(
            mode="vod", policy="vod_waterfill", delay_ms=1000, buffer_max_s=8.0, vod_safe_buffer_s=3.0,
        ),
    )
    hello = ladder.hello
    prior = StagePriorEstimator()
    sched = AdaptiveScheduler(Policy.VOD_WATERFILL, prior, prior, vod=True, safe_buffer_s=3.0)
    max_units = cfg.streaming.effective_max_units(float(hello.fps), backend.capabilities.frames_per_unit)
    rx = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities,
                             cfg.streaming.max_bytes, max_units)
    with (socket.create_server(("127.0.0.1", 0)) as listener,
          socket.create_connection(listener.getsockname()) as sender_conn):
        receiver_conn, _ = listener.accept()
        with receiver_conn, ThreadPoolExecutor(max_workers=1) as executor:
            peer = Channel(receiver_conn, 15)

            def receive():
                _, content, size = _wait_hello(peer, 15)
                actual_hello = read_hello(content)
                return ReceiverRuntime(cfg, peer, rx, tmp_path / "receiver",
                                       actual_hello, 15, 0).run(size)

            task = executor.submit(receive)
            tx = StreamSender(hello, cfg, sched)
            sender_rep = SenderRuntime(
                cfg, Channel(sender_conn, 15), tx, asset=None, video=None,
                encoder=None, timeout=15, output=tmp_path / "sender", asset_ladder=ladder,
            ).run()
            rx_rep = task.result(timeout=15)

    assert rx_rep["frame_drops"] == 0
    assert rx_rep["frames"] == 90
    assert rx_rep["forward_application_bytes"] == sender_rep["forward_application_bytes"]
    assert rx_rep["reverse_application_bytes"] == sender_rep["reverse_application_bytes"]
    gop_qps = [e["qp"] for e in sender_rep["events"] if e["kind"] == "VOD_GOP_QP_SELECTED"]
    assert len(gop_qps) == 3
    assert len(set(gop_qps)) >= 2


def test_cli_encode_profile_and_simulate_multi_qp_dispatch(tmp_path, monkeypatch):
    from adaptivetokstream import cli
    from adaptivetokstream.backends.upstream import sha256
    from adaptivetokstream.media import write_json

    backend = _FakePHTLikeBackend()
    monkeypatch.setattr(cli, "build_backend", lambda _cfg: backend)
    monkeypatch.setattr(cli, "_seed", lambda _seed_val: None)

    video = _long_prepared(60)
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    np.save(prep_dir / "frames.npy", video.frames)
    write_json(prep_dir / "video.json", {
        "width": 16, "height": 16, "fps": "30", "pts_us": list(video.pts_us),
        "frames_sha256": sha256(prep_dir / "frames.npy"),
    })

    # encode-video without --qp (default gop_frames=65) produces multi-QP ladder.json
    ladder_dir = tmp_path / "ladder_out"
    meta_ladder = cli.execute(cli.parser().parse_args([
        "encode-video", "--backend", "pht_ld", "--prepared", str(prep_dir), "--output", str(ladder_dir),
    ]))
    assert meta_ladder["kind"] == "ladder"
    assert meta_ladder["num_gops"] == 1
    assert (ladder_dir / "ladder.json").is_file()

    # Re-encode with --gop-frames 30 to cover 2 GOPs
    ladder_2gop = tmp_path / "ladder_2gop"
    meta_2gop = cli.execute(cli.parser().parse_args([
        "encode-video", "--backend", "pht_ld", "--prepared", str(prep_dir),
        "--gop-frames", "30", "--output", str(ladder_2gop),
    ]))
    assert meta_2gop["num_gops"] == 2

    # encode-video with --qp 32 produces single-QP asset.json
    single_dir = tmp_path / "single_out"
    cli.execute(cli.parser().parse_args([
        "encode-video", "--backend", "pht_ld", "--prepared", str(prep_dir),
        "--qp", "32", "--output", str(single_dir),
    ]))
    assert (single_dir / "asset.json").is_file() and not (single_dir / "ladder.json").exists()

    # profile-codec and simulate work directly on ladder_2gop
    from adaptivetokstream import profiling

    class _ConstantMetrics:
        batch_size = 4

        def compare_prefixes(self, source, recons):
            return [
                [{"mse": 0.01, "psnr": 20.0} for _ in range(len(source))]
                for _ in recons
            ]

    monkeypatch.setattr(profiling, "QualityMetrics", lambda *_a, **_kw: _ConstantMetrics())
    rd_dir = tmp_path / "rd_out"
    rd_res = cli.execute(cli.parser().parse_args([
        "profile-codec", "--backend", "pht_ld", "--prepared", str(prep_dir),
        "--asset", str(ladder_2gop), "--output", str(rd_dir), "--psnr-only",
    ]))
    assert rd_res["qps"] == [16, 32, 48, 63]

    sim_dir = tmp_path / "sim_out"
    sim_res = cli.execute(cli.parser().parse_args([
        "simulate", "--backend", "pht_ld", "--asset", str(ladder_2gop),
        "--rd", str(rd_dir / "rd.json"), "--mode", "vod", "--policy", "vod_waterfill",
        "--buffer-max-s", "8.0", "--vod-safe-buffer-s", "3.0", "--output", str(sim_dir),
    ]))
    assert sim_res["frame_drops"] == 0
    assert sim_res["scheduler"]["qp_calls"] == 2
