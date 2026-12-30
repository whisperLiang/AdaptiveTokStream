"""A causal event clock over real PCUs, TCP service, and CUDA decode completions."""

from __future__ import annotations

import heapq
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .asset import VideoAsset, VideoAssetLadder, load_vod_asset
from .backends.contracts import EncodedUnit, ProgressiveBackend, ProgressiveEncoder, UnitDecoder
from .buffer import ProgressiveReceiver
from .config import Config
from .estimator import OfflineRDEstimator, OracleEstimator, QualityEstimator, StagePriorEstimator
from .media import FrameAssembler, PreparedVideo, VideoWriter, write_json
from .network import BandwidthTrace, TraceLink, Transfer
from .playback import Playback
from .protocol import (
    DATA,
    EOS,
    HELLO,
    UNIT,
    Hello,
    ProgressivePacket,
    read_hello,
    read_unit,
)
from .scheduler import AdaptiveScheduler, Policy
from .streaming import ByteLedger, FeedbackState, StreamSender
from .transport import frame_message


def configured_trace(cfg: Config) -> BandwidthTrace:
    n = cfg.network
    if n.trace_path is not None:
        return BandwidthTrace.from_swift(n.trace_path, n.swift_path)
    return BandwidthTrace.constant(n.bandwidth_mbps)


def scheduler_for(cfg: Config, prior_path: Path | None, rd_path: Path | None,
                  future_service=None, *, hello: Hello | None = None,
                  asset_key: str | None = None) -> AdaptiveScheduler:
    mode = cfg.streaming.mode
    policy = Policy(cfg.streaming.policy)
    codec = hello.codec if hello is not None else None
    prior = StagePriorEstimator.load(prior_path, codec)
    if rd_path is not None and mode == "live":
        raise ValueError("Live scheduling cannot read a source-dependent offline RD table")
    quality: QualityEstimator = prior
    if rd_path is not None:
        rd_type = OracleEstimator if policy is Policy.ORACLE else OfflineRDEstimator
        quality = rd_type.load(prior, rd_path, codec, asset_key)
    if policy is Policy.ORACLE and rd_path is None:
        raise ValueError("restricted oracle requires real offline RD evidence")
    lead = 0.60 * cfg.streaming.delay_ms / 1000 if mode == "vod" else cfg.streaming.delay_ms / 1000
    return AdaptiveScheduler(policy, quality, prior, fixed_stage=cfg.streaming.fixed_stage,
                             horizon_ms=cfg.streaming.horizon_ms, vod=mode == "vod",
                             safe_buffer_s=cfg.streaming.vod_safe_buffer_s,
                             lazy_render_lead_s=lead,
                             max_useful_stage=cfg.streaming.max_useful_stage,
                             adaptive_suffix=cfg.streaming.adaptive_suffix,
                             leaky_bucket_budget=cfg.streaming.leaky_bucket_budget,
                             unified_rd_planner=cfg.streaming.unified_rd_planner,
                             mae_rate_control=cfg.streaming.mae_rate_control,
                             suffix_probe=cfg.streaming.suffix_probe,
                             opportunistic_suffix=cfg.streaming.opportunistic_suffix,
                             decoupled_ref_planner=cfg.streaming.decoupled_ref_planner,
                             opt_continuous_throttle=cfg.streaming.opt_continuous_throttle,
                             max_reference_stage=cfg.streaming.max_reference_stage,
                             ref_budget_share=cfg.streaming.ref_budget_share,
                             oracle_service=future_service)


def make_hello(cfg: Config, backend: ProgressiveBackend, asset: VideoAsset | None,
               video: PreparedVideo | None, *, asset_ladder: VideoAssetLadder | None = None) -> Hello:
    s = cfg.streaming
    if s.mode == "vod":
        source_hello = asset.hello if asset is not None else (asset_ladder.hello if asset_ladder is not None else None)
        if source_hello is None:
            raise ValueError("VOD requires a pre-encoded --asset or asset ladder")
        if source_hello.codec != backend.identity:
            raise ValueError("VOD asset codec identity differs from the selected backend")
        return replace(source_hello, delay_ms=s.delay_ms)
    if video is None or asset is not None or asset_ladder is not None:
        raise ValueError("Live requires --prepared and makes its own encoding decisions")
    return Hello(1, backend.identity, backend.capabilities, video.width, video.height,
                 video.fps, video.pts_us, "live", s.delay_ms)


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    value: Any = None


class Simulation:
    def __init__(self, cfg: Config, hello: Hello, backend: ProgressiveBackend,
                 scheduler: AdaptiveScheduler, trace: BandwidthTrace, asset: VideoAsset | None,
                 video: PreparedVideo | None, sink: Callable[[Any, int], None] | None = None, *,
                 encoder: ProgressiveEncoder | None = None, decoder: UnitDecoder | None = None,
                 asset_ladder: VideoAssetLadder | None = None):
        self.config = cfg
        self.hello = hello
        self.tx = StreamSender(hello, cfg, scheduler)
        self.forward = TraceLink(trace, cfg.network.rtt_ms, cfg.network.jitter_ms, cfg.seed)
        self.reverse = TraceLink(BandwidthTrace.constant(100), cfg.network.rtt_ms, 0, cfg.seed)
        self.rx_ledger = ByteLedger()
        self.reuse_decoder = decoder is not None
        self.reuse_encoder = encoder is not None
        if decoder is None:
            decoder = backend.create_decoder(
                isolated=hello.mode == "live" and backend.capabilities.isolate_native_peers)
        else:
            decoder.reset()
        max_units = self.tx.max_units
        receiver = ProgressiveReceiver(decoder, backend.identity, backend.capabilities,
                                       cfg.streaming.max_bytes, max_units)
        caps = backend.capabilities
        lazy_render = bool(
            (caps.incremental_entropy_decode and hello.mode != "live")
            or (not caps.incremental_entropy_decode and caps.layers > 1)
        )
        defer_partial = bool(not lazy_render and hello.mode == "live" and caps.incremental_entropy_decode)
        atomic_policy = cfg.streaming.policy if scheduler.policy.atomic_delivery else None
        locked = scheduler.locked_stages if scheduler.policy is Policy.ATOMIC_STAGE else None
        self.play = Playback(hello, receiver, sink, lazy_render=lazy_render,
                             defer_partial_prefix=defer_partial,
                             atomic_policy=atomic_policy, locked_stages=locked,
                             max_useful_stage=cfg.streaming.max_useful_stage,
                             overlap_pre_decode=cfg.streaming.overlap_pre_decode,
                             adaptive_suffix=cfg.streaming.adaptive_suffix,
                             opportunistic_suffix=cfg.streaming.opportunistic_suffix)
        self.encoder: ProgressiveEncoder | None = None
        self.assembly: FrameAssembler | None = None
        self.asset = iter(asset) if asset is not None else None
        self.asset_ladder = asset_ladder
        if hello.mode == "live":
            self._init_live(backend, video, encoder)
        self.captured = 0
        self.encode_busy = False
        self.hello_arrived = False
        self.eos_acked = False
        self.eos_reply_sent = False
        self.feedback = FeedbackState(cfg.streaming.feedback_ms / 1000, measured_link=True,
                                      immediate_retire=hello.mode == "live" and cfg.streaming.immediate_retire)
        self.queue: list[tuple[float, int, Event]] = []
        self.sequence = itertools.count()
        self.wake_at: float | None = None
        self.feedback_at: float | None = None
        self.peak_reserved = 0
        self.now = 0.0

    def _init_live(self, backend: ProgressiveBackend, video: PreparedVideo | None,
                   encoder: ProgressiveEncoder | None) -> None:
        assert video is not None
        self.encoder = encoder if encoder is not None else backend.create_encoder()
        if encoder is not None:
            encoder.reset()
        gop = backend.capabilities.effective_gop(self.config.streaming.gop_frames)
        self.assembly = FrameAssembler(video, backend.capabilities, gop)

    def push(self, at: float, kind: str, value: Any = None) -> None:
        if at < self.now - 1e-9:
            raise RuntimeError("event tried to travel backwards in time")
        heapq.heappush(self.queue, (at, next(self.sequence), Event(kind, value)))

    def run(self) -> dict:
        try:
            return self._run()
        finally:
            if self.play.receiver.in_flight is not None:
                self.play.receiver.fail_decode(self.play.receiver.in_flight)
            if self.reuse_decoder:
                self.play.receiver.reset()
            else:
                self.play.receiver.close()
            if self.encoder is not None and not self.reuse_encoder:
                self.encoder.close()

    def _run(self) -> dict:
        self.push(0, "PULSE")
        if self.assembly is not None:
            self.push(0, "FRAME_CAPTURED")
        while self.queue:
            self._next_events()
            self._drive()
            if self.eos_acked and self.play.done and self.play.receiver.in_flight is None:
                break
        if not self.eos_acked or not self.play.done:
            raise RuntimeError("simulation ran out of events before EOS and playback completed")
        tx, rx = self._verified_ledgers()
        return {**self.play.report(), "sender": tx, "receiver": rx,
                "sender_events": self.tx.events, "peak_receive_reserved_bytes": self.peak_reserved,
                "scheduler": self.tx.scheduler_metrics(),
                "clock": "event simulation with measured CUDA service and serialized application bytes",
                "encoder_compute_online": self.hello.mode == "live"}

    def _verified_ledgers(self) -> tuple[dict, dict]:
        tx, rx = self.tx.ledger.report(), self.rx_ledger.report()
        for key in ("forward_application_bytes", "reverse_application_bytes"):
            if tx[key] != rx[key]:
                raise RuntimeError(f"simulated application byte ledgers disagree: {key}")
        return tx, rx

    def _next_events(self) -> None:
        self.now, _, event = heapq.heappop(self.queue)
        self._dispatch(event)
        while self.queue and self.queue[0][0] == self.now:
            self._dispatch(heapq.heappop(self.queue)[2])

    def _dispatch(self, event: Event) -> None:
        if event.kind == "FORWARD":
            self._arrive(*event.value)
        elif event.kind == "REVERSE":
            self._feedback_arrive(event.value)
        elif event.kind == "FRAME_CAPTURED":
            self._capture()
        elif event.kind == "ENCODE_DONE":
            self._encode_done(event.value)
        elif event.kind == "DECODE_DONE":
            job, result = event.value
            self.play.decoded(job, result, self.now)
            if job.render or self.feedback.decode_ms <= 0.0:
                self.feedback.decode_ms = self.play.render_decode_ms() or result.cost.elapsed_ms
        else:
            self._clear_timer(event.kind)

    def _clear_timer(self, kind: str) -> None:
        if kind == "PLAYBACK" and self.now == self.wake_at:
            self.wake_at = None
        elif kind == "FEEDBACK" and self.now == self.feedback_at:
            self.feedback_at = None

    def _drive(self) -> None:
        if self.hello_arrived:
            self.play.advance(self.now)
            self._playback_timer()
            self._decode()
            self._send_feedback()
        self._offer_vod()
        self._encode_ready()
        if self.forward.available_at <= self.now and (wire := self.tx.message(self.now, self.forward.available_at)):
            self._enqueue_forward(wire)

    def _enqueue_forward(self, wire: bytes) -> None:
        self.tx.sent(wire)
        transfer = self.forward.send(len(wire), self.now)
        self.push(transfer.delivery, "FORWARD", (wire, transfer))
        if wire[4:5] == DATA:
            self.tx.events[-1].update(
                network_queue_ms=(transfer.service_start - self.now) * 1000,
                network_transfer_ms=(transfer.service_end - transfer.service_start) * 1000,
                propagation_ms=(transfer.delivery - transfer.service_end) * 1000,
            )
        if transfer.service_end > self.now:
            self.push(transfer.service_end, "PULSE")

    def _arrive(self, wire: bytes, transfer: Transfer) -> None:
        kind, body = wire[4:5], wire[5:]
        self.rx_ledger.forward(kind, body, len(wire))
        if kind == HELLO:
            if read_hello(body) != self.hello:
                raise ValueError("simulated HELLO negotiation failed")
            self.hello_arrived = True
            self.feedback.observe(len(wire), transfer.service_end - transfer.service_start)
        elif kind == UNIT:
            self.play.begin_unit(read_unit(body, self.hello))
            self.peak_reserved = max(self.peak_reserved, self.play.receiver.reserved)
            self.feedback.observe(len(wire), transfer.service_end - transfer.service_start)
        elif kind == DATA:
            packet = ProgressivePacket.deserialize(body)
            self.play.receive(packet, self.now)
            self.play.events[-1].update(
                network_service_ms=(transfer.service_end - transfer.service_start) * 1000,
                propagation_ms=(transfer.delivery - transfer.service_end) * 1000,
            )
            self.feedback.observe(len(wire), transfer.service_end - transfer.service_start)
        elif kind == EOS:
            self.play.eos = True
        else:
            raise ValueError("unexpected forward message")

    def _offer_vod(self) -> None:
        if self.asset_ladder is not None:
            self._offer_vod_ladder()
            return
        if self.asset is None or self.tx.exhausted:
            return
        while self.tx.may_offer:
            unit = next(self.asset, None)
            if unit is None:
                self.tx.exhausted = True
                break
            self.tx.offer(unit)

    def _offer_vod_ladder(self) -> None:
        assert self.asset_ladder is not None
        self.tx.offer_vod_ladder(
            self.asset_ladder, self.now, self.forward.available_at, require_status=True,
        )

    def _capture(self) -> None:
        self.play.log("FRAME_CAPTURED", self.now, frame=self.captured)
        self.captured += 1
        if self.captured < len(self.hello.pts_us):
            self.push((self.hello.pts_us[self.captured] - self.hello.pts_us[0]) / 1e6,
                      "FRAME_CAPTURED")

    def _encode_ready(self) -> None:
        if self.assembly is None or self.encode_busy:
            return
        if self.config.streaming.shared_gpu and self.play.receiver.in_flight:
            return
        if ready := self.tx.take_live(self.assembly, self.captured, self.now, self.forward.available_at):
            frames, intra = ready
            frame = frames.frame_ids[0]
            self.play.log("UNIT_READY", (frames.pts_us[-1] - self.hello.pts_us[0]) / 1e6,
                          unit=frame, frames=len(frames.frame_ids),
                          capture_wait_ms=(frames.pts_us[-1] - frames.pts_us[0]) / 1000)
            dyn_ref = bool(
                getattr(self.encoder, "supports_dynamic_reference", False)
                and self.tx.scheduler.policy.stage_stepping
                and (
                    not self.config.streaming.adaptive_suffix
                    or self.config.streaming.unified_rd_planner
                )
            )
            qp, ref_stage = self.tx.choose_encoding_plan(
                frame, len(frames.frame_ids), intra=intra, now=self.now,
                available=self.forward.available_at, allow_dynamic_ref=dyn_ref,
            )
            last_capture = (frames.pts_us[-1] - self.hello.pts_us[0]) / 1e6
            self.play.log("ENCODE_START", self.now, unit=frame, qp=qp,
                          encode_queue_ms=max(0, self.now - last_capture) * 1000)
            began = time.perf_counter()
            assert self.encoder is not None
            if dyn_ref:
                packet = self.encoder.encode(frames, qp=qp, force_intra=intra, reference_stage=ref_stage)
            else:
                packet = self.encoder.encode(frames, qp=qp, force_intra=intra)
            elapsed = time.perf_counter() - began
            self.encode_busy = True
            serialized_ms = getattr(self.encoder, "last_serialize_ms", None)
            self.push(self.now + elapsed, "ENCODE_DONE", (packet, elapsed, serialized_ms))

    def _encode_done(self, value: tuple[EncodedUnit, float, float | None]) -> None:
        encoded, elapsed, serialized_ms = value
        self.encode_busy = False
        d = encoded.descriptor
        self.play.log("ENCODE_DONE", self.now, unit=d.unit_id, encode_ms=1000 * elapsed,
                      qp=d.qp, serialize_ms=serialized_ms, full_stage=d.full_stage)
        self.tx.offer(encoded, now=self.now)
        assert self.assembly is not None
        self.tx.exhausted = self.assembly.plan() is None

    def _decode(self) -> None:
        if self.encode_busy and self.config.streaming.shared_gpu:
            return
        if job := self.play.decode_ready(self.now):
            try:
                result = job.run(self.play.receiver.decoder)
            except Exception:
                self.play.receiver.fail_decode(job)
                raise
            self.push(self.now + result.cost.elapsed_ms / 1000, "DECODE_DONE", (job, result))

    def _playback_timer(self) -> None:
        at = self.play.next_wakeup(self.now)
        if at != float("inf") and at > self.now and at != self.wake_at:
            self.wake_at = at
            self.push(at, "PLAYBACK")

    def _feedback(self, wire: bytes) -> None:
        self.rx_ledger.reverse(len(wire))
        result = self.reverse.send(len(wire), self.now)
        self.push(result.delivery, "REVERSE", wire)

    def _send_feedback(self) -> None:
        finished = self.play.eos and self.play.done and self.play.receiver.in_flight is None
        final = finished and not self.eos_reply_sent
        for wire in self.feedback.messages(self.play, self.now, final=final):
            self._feedback(wire)
        if self.feedback.pending(self.play) and self.feedback_at is None:
            next_status = self.feedback.last_status + self.feedback.interval
            self.feedback_at = max(self.now, next_status)
            self.push(self.feedback_at, "FEEDBACK")
        if final:
            self.eos_reply_sent = True
            self._feedback(frame_message(EOS, b""))

    def _feedback_arrive(self, wire: bytes) -> None:
        kind = wire[4:5]
        if self.tx.feedback(kind, wire[5:], len(wire), self.now) is not None and self.assembly:
            self.assembly.recover = True
        if kind == EOS:
            self.eos_acked = True


def simulate(config: Config, backend: ProgressiveBackend, output: Path, *,
             asset_path: Path | None = None, video: PreparedVideo | None = None,
             prior_path: Path | None = None, rd_path: Path | None = None,
             save_video: bool = False, trace: BandwidthTrace | None = None,
             asset_ladder: VideoAssetLadder | None = None) -> dict:
    if asset_path is not None and asset_ladder is not None:
        raise ValueError("supply either asset_path or asset_ladder, not both")
    asset: VideoAsset | None = None
    if asset_path is not None:
        asset, asset_ladder = load_vod_asset(asset_path)
    hello = make_hello(config, backend, asset, video, asset_ladder=asset_ladder)
    trace = trace or configured_trace(config)
    asset_key = (
        asset.metadata["cache_key"] if asset is not None
        else (asset_ladder.cache_key if asset_ladder is not None else None)
    )
    scheduler = scheduler_for(
        config, prior_path, rd_path, trace.finish if config.streaming.policy == "oracle" else None,
        hello=hello, asset_key=asset_key,
    )
    if save_video:
        with VideoWriter(output / "reconstruction.nut", hello.width, hello.height, hello.fps) as writer:
            report = Simulation(config, hello, backend, scheduler, trace, asset, video, writer.write,
                                asset_ladder=asset_ladder).run()
    else:
        report = Simulation(config, hello, backend, scheduler, trace, asset, video,
                            asset_ladder=asset_ladder).run()
    report["effective_config"] = config.to_dict()
    report["trace"] = {"time_seconds": trace.times, "mbps": trace.mbps}
    if asset is not None:
        report["preencode_ms"] = asset.metadata["preencode_wall_ms"]
        report["asset_storage_bytes"] = asset.metadata["storage_bytes"]
    elif asset_ladder is not None:
        report["preencode_ms"] = asset_ladder.preencode_wall_ms
        report["asset_storage_bytes"] = asset_ladder.storage_bytes
    write_json(output / "simulation.json", report)
    return report
