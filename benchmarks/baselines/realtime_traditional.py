"""Real-time stateful H.264 (MAE-style) and H.265 (zerolatency) baselines for Level 1 and Kernel TCP."""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import glob
import heapq
import select
import socket
import struct
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np

from adaptivetokstream.media import PreparedVideo, read_prepared, read_prepared_metadata, write_json
from adaptivetokstream.metrics import QualityMetrics, aggregate_quality
from adaptivetokstream.network import BandwidthTrace, ThroughputEstimator, TraceLink
from adaptivetokstream.playback import summarize_e2e_latencies
from adaptivetokstream.socket_runtime import ReceiverReadAudit, _linux_tcp_telemetry
from adaptivetokstream.udp_transport import (
    MAX_CHUNK_BYTES,
    PKT_DATA,
    PKT_FEEDBACK,
    PKT_HELLO,
    PKT_HELLO_ACK,
    TIER_BASE,
    FeedbackPayload,
    UdpCongestionControl,
    UdpPacket,
    UdpReceiverReassembler,
    UdpSendScheduler,
    decode_rtt_ms,
    encode_ts_us,
)
from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached

ROOT = Path(__file__).resolve().parents[2]
SWIFT_ROOT = ROOT / "third_party/swift"
_PKT_HDR = struct.Struct(">IBQ")  # frame_id (u32), flags (u8: bit0=idr), pts_us (u64)
_UDP_FRAME_HDR = struct.Struct(">IBQi")  # frame_id (u32), flags (u8: bit0=idr), pts_us (u64), payload_len (i32)
_FEEDBACK_HDR = struct.Struct(">IQd")  # last_rx_frame (u32), rx_bytes (u64), goodput_bps (f64)
_PLI_HDR = struct.Struct(">1sI")  # b"P", missed_frame_id
_H264_EOS = b"E"


class _X264Nal(ctypes.Structure):
    _fields_ = [
        ("i_ref_idc", ctypes.c_int),
        ("i_type", ctypes.c_int),
        ("b_long_startcode", ctypes.c_int),
        ("i_first_mb", ctypes.c_int),
        ("i_last_mb", ctypes.c_int),
        ("i_payload", ctypes.c_int),
        ("p_payload", ctypes.POINTER(ctypes.c_uint8)),
        ("i_padding", ctypes.c_int),
    ]


class _X264Image(ctypes.Structure):
    _fields_ = [
        ("i_csp", ctypes.c_int),
        ("i_plane", ctypes.c_int),
        ("i_stride", ctypes.c_int * 4),
        ("plane", ctypes.POINTER(ctypes.c_uint8) * 4),
    ]


class _X264Pic(ctypes.Structure):
    _fields_ = [
        ("i_type", ctypes.c_int),
        ("i_qpplus1", ctypes.c_int),
        ("i_pic_struct", ctypes.c_int),
        ("b_keyframe", ctypes.c_int),
        ("i_pts", ctypes.c_int64),
        ("i_dts", ctypes.c_int64),
        ("param", ctypes.c_void_p),
        ("img", _X264Image),
        ("prop", ctypes.c_void_p),
        ("opaque", ctypes.c_void_p),
        ("extra_sei_num", ctypes.c_int),
        ("extra_sei_buf", ctypes.c_void_p),
        ("extra_sei_free", ctypes.c_void_p),
        ("hrd_timing", ctypes.c_double * 4),
        ("pad", ctypes.c_byte * 256),
    ]


def _load_x264_lib() -> tuple[ctypes.CDLL, Any]:
    candidates = sorted(glob.glob(str(Path(av.__file__).resolve().parent.parent / "av.libs/libx264-*.so.*")))
    candidates += sorted(glob.glob(str(ROOT / "artifacts/env/native/av.libs/libx264-*.so.*")))
    candidates += ["libx264.so.165", "libx264.so.164", "libx264.so.163", "libx264.so"]
    last_err: Exception | None = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError as exc:
            last_err = exc
            continue
        for build in (165, 164, 163, 162, 161, 160):
            fn = getattr(lib, f"x264_encoder_open_{build}", None)
            if fn is not None:
                return lib, fn
    raise RuntimeError(f"Could not load libx264 with x264_encoder_open_*: {last_err}")


class RealtimeX264Encoder:
    """Native libx264 encoder with true mid-stream x264_encoder_reconfig() bitrate control."""

    def __init__(self, width: int, height: int, fps: int, bitrate_bps: int, *, keyint: int = 129, vbv_ms: int = 200):
        self.lib, open_fn = _load_x264_lib()
        self.lib.x264_param_default_preset.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.x264_param_default_preset.restype = ctypes.c_int
        self.lib.x264_param_parse.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.x264_param_parse.restype = ctypes.c_int
        self.lib.x264_param_apply_profile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.x264_param_apply_profile.restype = ctypes.c_int
        open_fn.argtypes = [ctypes.c_void_p]
        open_fn.restype = ctypes.c_void_p
        self.lib.x264_encoder_reconfig.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.x264_encoder_reconfig.restype = ctypes.c_int
        self.lib.x264_picture_init.argtypes = [ctypes.c_void_p]
        self.lib.x264_encoder_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(_X264Nal)),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(_X264Pic),
            ctypes.POINTER(_X264Pic),
        ]
        self.lib.x264_encoder_encode.restype = ctypes.c_int
        self.lib.x264_encoder_close.argtypes = [ctypes.c_void_p]

        self.param = ctypes.create_string_buffer(8192)
        if self.lib.x264_param_default_preset(self.param, b"ultrafast", b"zerolatency") != 0:
            raise RuntimeError("x264_param_default_preset failed")
        ints = (ctypes.c_int * 64).from_buffer(self.param)
        ints[7] = int(width)
        ints[8] = int(height)
        kbps = max(100, round(bitrate_bps / 1000.0))
        buf_kbits = max(50, round(kbps * vbv_ms / 1000.0))
        opts = [
            (b"fps", f"{int(fps)}/1".encode()),
            (b"keyint", str(int(keyint)).encode()),
            (b"scenecut", b"0"),
            (b"bframes", b"0"),
            (b"rc-lookahead", b"0"),
            (b"repeat-headers", b"1"),
            (b"log-level", b"none"),
            (b"bitrate", str(kbps).encode()),
            (b"vbv-maxrate", str(kbps).encode()),
            (b"vbv-bufsize", str(buf_kbits).encode()),
        ]
        for k, v in opts:
            self.lib.x264_param_parse(self.param, k, v)
        self.lib.x264_param_apply_profile(self.param, b"baseline")
        self.enc = open_fn(self.param)
        if not self.enc:
            raise RuntimeError("x264_encoder_open failed")
        self.pic_in = _X264Pic()
        self.pic_out = _X264Pic()
        self.lib.x264_picture_init(ctypes.byref(self.pic_in))
        self.pic_in.img.i_csp = 2  # X264_CSP_I420
        self.pic_in.img.i_plane = 3
        self._last_kbps = kbps
        self._vbv_ms = vbv_ms

    def reconfigure(self, bitrate_bps: int, *, vbv_ms: int | None = None) -> None:
        kbps = max(100, round(bitrate_bps / 1000.0))
        ms = self._vbv_ms if vbv_ms is None else vbv_ms
        if abs(kbps - self._last_kbps) / max(1, self._last_kbps) < 0.03 and ms == self._vbv_ms:
            return
        buf_kbits = max(50, round(kbps * ms / 1000.0))
        self.lib.x264_param_parse(self.param, b"bitrate", str(kbps).encode())
        self.lib.x264_param_parse(self.param, b"vbv-maxrate", str(kbps).encode())
        self.lib.x264_param_parse(self.param, b"vbv-bufsize", str(buf_kbits).encode())
        self.lib.x264_encoder_reconfig(self.enc, self.param)
        self._last_kbps = kbps
        self._vbv_ms = ms

    def encode(self, rgb_chw: np.ndarray, idx: int, *, force_idr: bool = False) -> tuple[bytes, bool]:
        hwc = np.ascontiguousarray(rgb_chw.transpose(1, 2, 0))
        yuv = av.VideoFrame.from_ndarray(hwc, format="rgb24").reformat(format="yuv420p")
        p0 = np.ascontiguousarray(yuv.planes[0])
        p1 = np.ascontiguousarray(yuv.planes[1])
        p2 = np.ascontiguousarray(yuv.planes[2])
        self.pic_in.img.i_stride[0] = yuv.planes[0].line_size
        self.pic_in.img.i_stride[1] = yuv.planes[1].line_size
        self.pic_in.img.i_stride[2] = yuv.planes[2].line_size
        self.pic_in.img.plane[0] = p0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self.pic_in.img.plane[1] = p1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self.pic_in.img.plane[2] = p2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self.pic_in.i_pts = int(idx)
        self.pic_in.i_type = 2 if force_idr else 0  # X264_TYPE_IDR=2, X264_TYPE_AUTO=0
        nals = ctypes.POINTER(_X264Nal)()
        nnal = ctypes.c_int(0)
        fsize = self.lib.x264_encoder_encode(
            self.enc, ctypes.byref(nals), ctypes.byref(nnal),
            ctypes.byref(self.pic_in), ctypes.byref(self.pic_out),
        )
        if fsize < 0:
            raise RuntimeError(f"x264_encoder_encode failed: {fsize}")
        raw = b"".join(ctypes.string_at(nals[j].p_payload, nals[j].i_payload) for j in range(nnal.value))
        return raw, bool(self.pic_out.b_keyframe)

    def close(self) -> None:
        if getattr(self, "enc", None):
            self.lib.x264_encoder_close(self.enc)
            self.enc = None


def _create_encoder(kind: str, width: int, height: int, fps: int, bitrate_bps: int) -> Any:
    if kind in ("h264_mae", "h264_webrtc_gcc"):
        vbv_ms = 120 if kind == "h264_mae" else 250
        return RealtimeX264Encoder(width, height, fps, bitrate_bps, keyint=129, vbv_ms=vbv_ms)
    enc = av.CodecContext.create("libx265", "w")
    enc.width = width
    enc.height = height
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, fps)
    enc.framerate = Fraction(fps, 1)
    enc.gop_size = 129
    enc.bit_rate = int(bitrate_bps)
    enc.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "x265-params": "log-level=error:rc-lookahead=0:bframes=0:scenecut=0",
    }
    enc.open()
    return enc


def _create_decoder(kind: str) -> av.CodecContext:
    codec_name = "h264" if kind in ("h264_mae", "h264_webrtc_gcc") else "hevc"
    dec = av.CodecContext.create(codec_name, "r")
    dec.open()
    return dec


def _encode_frame(enc: Any, rgb_chw: np.ndarray, idx: int, *, force_idr: bool) -> bytes:
    if isinstance(enc, RealtimeX264Encoder):
        raw, _ = enc.encode(rgb_chw, idx, force_idr=force_idr)
        return raw
    hwc = np.ascontiguousarray(rgb_chw.transpose(1, 2, 0))
    vf = av.VideoFrame.from_ndarray(hwc, format="rgb24").reformat(format="yuv420p")
    vf.pts = idx
    if force_idr:
        vf.pict_type = av.video.frame.PictureType.I
    pkts = enc.encode(vf)
    return b"".join(bytes(p) for p in pkts)


def _decode_packet(dec: av.CodecContext, payload: bytes) -> np.ndarray | None:
    if not payload:
        return None
    pkt = av.Packet(payload)
    frames = dec.decode(pkt)
    if not frames:
        return None
    return frames[-1].to_ndarray(format="rgb24").transpose(2, 0, 1).copy()


def _select_bitrate(
    kind: str,
    goodput_bps: float,
    inflight_bytes: int,
    overshoot_bytes: float,
    min_bps: int = 180_000,
    max_bps: int = 25_000_000,
) -> int:
    if kind == "h264_mae":
        # MAE-style queue-backlog & overshoot-compensated rate selection
        tau_s = 0.20
        drain_penalty_bps = max(0.0, inflight_bytes + 0.35 * max(0.0, overshoot_bytes)) * 8.0 / tau_s
        target = 0.88 * goodput_bps - drain_penalty_bps
        floor_bps = max(min_bps, round(0.30 * goodput_bps)) if inflight_bytes < 40_000 else min_bps
    elif kind == "h264_webrtc_gcc":
        # WebRTC-GCC smoothed delivery target with gentle pacing-queue drain backoff
        drain_penalty_bps = max(0.0, inflight_bytes - 16_384) * 8.0 / 0.35
        target = 0.85 * goodput_bps - drain_penalty_bps
        floor_bps = min_bps
    else:
        target = 0.85 * goodput_bps
        floor_bps = min_bps
    return int(max(floor_bps, min(max_bps, target)))


def _score_timeline(
    video: PreparedVideo,
    displayed_rgb: list[np.ndarray],
    display_rows: list[dict[str, Any]],
    *,
    fwd_app_bytes: int,
    used_bytes: int,
    wasted_bytes: int,
    metrics: QualityMetrics | None,
    compute_vmaf_flag: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(video.pts_us)
    arr_rec = np.stack(displayed_rgb)
    arr_ref = np.asarray(video.frames[:n])
    vmaf_fut = None
    if compute_vmaf_flag:
        ref_yuv = cached_ref_yuv(video, f"{video.path.name}_{n}f")
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        vmaf_fut = pool.submit(compute_vmaf_cached, ref_yuv, arr_rec, threads=16)
    else:
        pool = None
    q_rows: list[dict[str, float]] = []
    if metrics is not None:
        q_rows.extend(metrics.frames(arr_ref, arr_rec))
    else:
        for i in range(n):
            mse = float(np.mean((arr_ref[i].astype(np.float64) / 255.0 - arr_rec[i].astype(np.float64) / 255.0) ** 2))
            q_rows.append({"mse": mse, "psnr": -10.0 * np.log10(max(mse, 1e-12))})
    vmaf_scores = (vmaf_fut.result() or None) if vmaf_fut is not None else None
    if pool is not None:
        pool.shutdown(wait=False)
    if vmaf_scores is not None:
        for r, v in zip(q_rows, vmaf_scores, strict=True):
            r["vmaf"] = float(v)

    agg = aggregate_quality(q_rows)
    psnrs = np.array([r["psnr"] for r in q_rows], dtype=np.float64)
    vmafs = np.array([r.get("vmaf", 0.0) for r in q_rows], dtype=np.float64)
    delays_ms = np.array([(r["displayed_at"] - r["capture_s"]) * 1000.0 for r in display_rows], dtype=np.float64)
    source_s = max(1.0 / float(video.fps), (video.pts_us[-1] - video.pts_us[0]) / 1e6 + 1.0 / float(video.fps))
    on_time_unique = sum(1 for r in display_rows if not r["missed"])
    miss_rate = sum(1 for r in display_rows if r["missed"]) / n

    # Stall ratio: consecutive missed/frozen spans >= 200 ms
    stall_s = 0.0
    run_s = 0.0
    frame_dt = 1.0 / float(video.fps)
    for r in display_rows:
        if r["missed"]:
            run_s += frame_dt
        else:
            if run_s >= 0.2:
                stall_s += run_s
            run_s = 0.0
    if run_s >= 0.2:
        stall_s += run_s

    summary: dict[str, Any] = {
        "frames": n,
        "on_time_frames": on_time_unique,
        "playback_fps": round(on_time_unique / source_s, 3),
        "deadline_miss_rate": round(miss_rate, 5),
        "stall_ratio": round(stall_s / source_s, 5),
        "freeze_ratio": round(sum(1 for r in display_rows if r["missed"]) / n, 5),
        "mean_psnr_db": round(float(agg["mean_frame_psnr"]), 4),
        "pooled_psnr_db": round(float(agg["pooled_psnr"]), 4),
        "ms_ssim": round(float(agg.get("ms_ssim", 0.0)), 5),
        "lpips": round(float(agg.get("lpips", 0.0)), 5),
        "dists": round(float(agg.get("dists", 0.0)), 5),
        "mean_vmaf": round(float(np.mean(vmafs)), 3) if vmaf_scores is not None else None,
        "worst10_vmaf": round(float(np.percentile(vmafs, 10)), 3) if vmaf_scores is not None else None,
        "worst10_psnr": round(float(np.percentile(psnrs, 10)), 3),
        "latency_p50_ms": round(float(np.percentile(delays_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(delays_ms, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(delays_ms, 99)), 2),
        "forward_application_bytes": int(fwd_app_bytes),
        "used_for_playback_bytes": int(used_bytes),
        "wasted_bytes": int(wasted_bytes),
        "eta_useful": round(used_bytes / max(1, fwd_app_bytes), 5),
        "actual_sent_mbps": round(fwd_app_bytes * 8.0 / source_s / 1e6, 4),
        "vmaf_per_frame": [round(float(x), 3) for x in vmafs] if vmaf_scores is not None else [],
        "psnr_per_frame": [round(float(x), 3) for x in psnrs],
        "playback": display_rows,
    }
    if extra:
        summary.update(extra)
    return summary


def simulate_traditional_live(
    video: PreparedVideo,
    trace: BandwidthTrace,
    *,
    kind: str,
    delay_ms: int,
    rtt_ms: float = 35.0,
    jitter_ms: float = 5.0,
    initial_mbps: float = 3.0,
    seed: int = 272026,
    metrics: QualityMetrics | None = None,
    compute_vmaf_flag: bool = True,
    dump_dir: Path | None = None,
    dump_frames: list[int] | None = None,
) -> dict[str, Any]:
    """Level 1 TraceLink simulation of real-time H264-MAE-Style or H265-LL-Dynamic on shared timeline."""
    fps = round(float(video.fps))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    enc = _create_encoder(kind, video.width, video.height, fps, int(initial_mbps * 1e6))
    dec = _create_decoder(kind)
    link = TraceLink(trace, rtt_ms=rtt_ms, jitter_ms=jitter_ms, seed=seed)
    goodput = ThroughputEstimator(initial_mbps * 125_000, alpha=0.3)

    dec_free = 0.0
    last_decoded_rgb = np.zeros((3, video.height, video.width), dtype=np.uint8)
    displayed_rgb: list[np.ndarray] = []
    display_rows: list[dict[str, Any]] = []
    ts_series: list[dict[str, Any]] = []

    fwd_bytes = used_bytes = wasted_bytes = 0
    overshoot_bytes = 0.0
    need_idr = True
    arrived_queue: list[tuple[int, float, int, bytes, float]] = []

    try:
        # Causal frame-by-frame simulation synced to capture clock
        for i in range(n):
            t_cap = capture_times[i]
            due = deadlines[i]
            inflight = max(0.0, link.available_at - t_cap) * goodput.estimate
            # Proactive skip for H264-MAE if inflight queue already exceeds remaining deadline
            est_arrival_if_sent = max(t_cap, link.available_at) + rtt_ms / 2000.0
            if kind == "h264_mae" and i > 0 and est_arrival_if_sent + 0.012 > due:
                # Drain any packets ready before `due`
                while arrived_queue and arrived_queue[0][1] <= due:
                    fid, t_arr, sz, pay, _ = arrived_queue.pop(0)
                    t_dec0 = max(t_arr, dec_free)
                    t0 = time.perf_counter()
                    img = _decode_packet(dec, pay)
                    t_dec_s = time.perf_counter() - t0
                    dec_free = t_dec0 + t_dec_s
                    if img is not None and dec_free <= due:
                        last_decoded_rgb = img
                        used_bytes += sz
                    else:
                        wasted_bytes += sz
                displayed_rgb.append(last_decoded_rgb.copy())
                display_rows.append({
                    "frame": i, "capture_s": t_cap, "deadline": due, "displayed_at": due,
                    "missed": True, "skipped_tx": True, "bytes": 0, "stage": 0,
                })
                ts_series.append({"t": t_cap, "send_bps": 0.0, "queue_bytes": inflight, "est_bps": goodput.estimate * 8.0})
                continue

            target_bps = _select_bitrate(kind, goodput.estimate * 8.0, int(inflight), overshoot_bytes)
            if isinstance(enc, RealtimeX264Encoder):
                enc.reconfigure(target_bps)
            else:
                enc.bit_rate = target_bps
            t_enc0 = time.perf_counter()
            payload = _encode_frame(enc, video.frames[i], i, force_idr=(need_idr or i % 129 == 0))
            t_enc_s = time.perf_counter() - t_enc0
            need_idr = False
            pkt_bytes = len(payload) + 17  # 4B frame + 13B RTP/PKT header parity
            fwd_bytes += pkt_bytes
            target_frame_bytes = (target_bps / 8.0) / fps
            overshoot_bytes = 0.5 * overshoot_bytes + (pkt_bytes - target_frame_bytes)

            t_send = t_cap + t_enc_s
            xfer = link.send(pkt_bytes, t_send)
            svc = max(1e-4, xfer.service_end - xfer.service_start)
            if xfer.delivery <= due + 0.5:
                goodput.observe(pkt_bytes, svc)
            arrived_queue.append((i, xfer.delivery, pkt_bytes, payload, due))

            # Process receiver arrivals up to `due`
            got_this = False
            still_pending: list[tuple[int, float, int, bytes, float]] = []
            for item in arrived_queue:
                fid, t_arr, sz, pay, _item_due = item
                if t_arr <= due:
                    t_dec0 = max(t_arr, dec_free)
                    td0 = time.perf_counter()
                    img = _decode_packet(dec, pay)
                    t_dec_s = time.perf_counter() - td0
                    dec_free = t_dec0 + t_dec_s
                    if img is not None and dec_free <= due:
                        last_decoded_rgb = img
                        used_bytes += sz
                        if fid == i:
                            got_this = True
                    else:
                        wasted_bytes += sz
                else:
                    still_pending.append(item)
            arrived_queue = still_pending

            displayed_rgb.append(last_decoded_rgb.copy())
            display_rows.append({
                "frame": i, "capture_s": t_cap, "deadline": due, "displayed_at": due,
                "missed": not got_this, "skipped_tx": False, "bytes": pkt_bytes,
                "stage": 1 if got_this else 0,
            })
            ts_series.append({
                "t": t_cap,
                "send_bps": pkt_bytes * 8.0 * fps,
                "queue_bytes": max(0.0, link.available_at - t_cap) * goodput.estimate,
                "est_bps": goodput.estimate * 8.0,
                "overshoot_bytes": overshoot_bytes,
            })
    finally:
        if isinstance(enc, RealtimeX264Encoder):
            enc.close()

    # Any packets left undelivered after session end count as wasted
    wasted_bytes += sum(item[2] for item in arrived_queue)

    if dump_dir is not None and dump_frames:
        import cv2

        dump_dir.mkdir(parents=True, exist_ok=True)
        for fi in dump_frames:
            if 0 <= fi < len(displayed_rgb):
                hwc = np.ascontiguousarray(displayed_rgb[fi].transpose(1, 2, 0))
                cv2.imwrite(str(dump_dir / f"frame_{fi:04d}.png"), cv2.cvtColor(hwc, cv2.COLOR_RGB2BGR))

    return _score_timeline(
        video, displayed_rgb, display_rows,
        fwd_app_bytes=fwd_bytes, used_bytes=used_bytes, wasted_bytes=wasted_bytes,
        metrics=metrics, compute_vmaf_flag=compute_vmaf_flag,
        extra={"kind": kind, "delay_ms": delay_ms, "time_series": ts_series},
    )


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def run_traditional_receiver(
    *,
    kind: str,
    host: str,
    port: int,
    ready_file: Path,
    video_path: Path,
    delay_ms: int,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video = read_prepared(video_path)
    dec = _create_decoder(kind)
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    with socket.create_server((host, port)) as srv:
        srv.settimeout(timeout)
        write_json(ready_file, {"port": srv.getsockname()[1]})
        conn, _ = srv.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(0.01)
            t0 = time.monotonic()
            buf = bytearray()
            rx_bytes = 0
            last_rx_frame = 0
            last_fb_t = 0.0
            bytes_since_fb = 0
            used_bytes = wasted_bytes = 0
            last_decoded = np.zeros((3, video.height, video.width), dtype=np.uint8)
            displayed_rgb: list[np.ndarray] = []
            display_rows: list[dict[str, Any]] = []
            next_disp = 0
            decoded_frames: dict[int, tuple[np.ndarray, int]] = {}
            eos = False

            while not (eos and next_disp >= n):
                now = time.monotonic() - t0
                if now > timeout or now > deadlines[-1] + 15.0:
                    while next_disp < n:
                        displayed_rgb.append(last_decoded.copy())
                        display_rows.append({
                            "frame": next_disp, "capture_s": capture_times[next_disp],
                            "deadline": deadlines[next_disp], "displayed_at": now, "missed": True, "stage": 0,
                        })
                        next_disp += 1
                    break
                try:
                    chunk = conn.recv(131072)
                    if not chunk:
                        eos = True
                    else:
                        buf.extend(chunk)
                        rx_bytes += len(chunk)
                        bytes_since_fb += len(chunk)
                except TimeoutError:
                    pass
                except OSError:
                    eos = True

                while len(buf) >= 4:
                    plen = int.from_bytes(buf[:4], "big")
                    if plen == 0:
                        del buf[:4]
                        eos = True
                        break
                    if len(buf) < 4 + plen:
                        break
                    msg = bytes(buf[4 : 4 + plen])
                    del buf[: 4 + plen]
                    fid, _flags, _pts = _PKT_HDR.unpack_from(msg, 0)
                    pay = msg[_PKT_HDR.size :]
                    last_rx_frame = max(last_rx_frame, fid)
                    img = _decode_packet(dec, pay)
                    if fid < next_disp:
                        wasted_bytes += 4 + plen
                    elif img is not None:
                        decoded_frames[fid] = (img, 4 + plen)
                    else:
                        wasted_bytes += 4 + plen

                now = time.monotonic() - t0
                while next_disp < n and now >= deadlines[next_disp]:
                    due = deadlines[next_disp]
                    got = False
                    if next_disp in decoded_frames:
                        last_decoded, sz = decoded_frames.pop(next_disp)
                        used_bytes += sz
                        got = True
                    # Drop any stale packets older than next_disp
                    stale = [k for k in decoded_frames if k < next_disp]
                    for k in stale:
                        _, sz = decoded_frames.pop(k)
                        wasted_bytes += sz
                    displayed_rgb.append(last_decoded.copy())
                    display_rows.append({
                        "frame": next_disp, "capture_s": capture_times[next_disp],
                        "deadline": due, "displayed_at": now, "missed": not got,
                        "stage": 1 if got else 0,
                    })
                    next_disp += 1

                if now - last_fb_t >= 0.1 and bytes_since_fb > 0:
                    gp = bytes_since_fb / max(1e-3, now - last_fb_t)
                    try:
                        conn.sendall(_FEEDBACK_HDR.pack(last_rx_frame, rx_bytes, gp))
                    except OSError:
                        pass
                    bytes_since_fb = 0
                    last_fb_t = now
                if eos and next_disp < n:
                    # Wait until playback clock completes
                    time.sleep(0.005)

            # Drain stale leftover decoded frames
            for _, sz in decoded_frames.values():
                wasted_bytes += sz
            try:
                conn.sendall(_FEEDBACK_HDR.pack(n, rx_bytes, 0.0))
            except OSError:
                pass

    np.save(output_dir / "displayed_rgb.npy", np.stack(displayed_rgb))
    res = {
        "kind": kind,
        "delay_ms": delay_ms,
        "rx_application_bytes": rx_bytes,
        "used_for_playback_bytes": used_bytes,
        "wasted_bytes": wasted_bytes,
        "playback": display_rows,
    }
    write_json(output_dir / "receiver.json", res)
    return res


def run_traditional_sender(
    *,
    kind: str,
    host: str,
    port: int,
    video_path: Path,
    delay_ms: int,
    initial_mbps: float,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video = read_prepared(video_path)
    fps = round(float(video.fps))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]
    enc = _create_encoder(kind, video.width, video.height, fps, int(initial_mbps * 1e6))
    goodput = ThroughputEstimator(initial_mbps * 125_000, alpha=0.3)

    try:
        with socket.create_connection((host, port), timeout=timeout) as conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                conn.setsockopt(socket.IPPROTO_TCP, getattr(socket, "TCP_NOTSENT_LOWAT", 25), 16384)
            except OSError:
                pass
            conn.setblocking(False)
            t0 = time.monotonic()
            idx = 0
            fwd_bytes = 0
            overshoot = 0.0
            need_idr = True
            acked_bytes = 0
            fb_buf = bytearray()

            while idx < n:
                now = time.monotonic() - t0
                if now > timeout or now > deadlines[-1] + 2.0:
                    break
                # Read feedback
                try:
                    fb = conn.recv(4096)
                    if fb:
                        fb_buf.extend(fb)
                        while len(fb_buf) >= _FEEDBACK_HDR.size:
                            _, ack_b, gp_bps = _FEEDBACK_HDR.unpack_from(fb_buf, 0)
                            del fb_buf[: _FEEDBACK_HDR.size]
                            acked_bytes = max(acked_bytes, ack_b)
                            if gp_bps > 0:
                                goodput.observe(gp_bps, 1.0)
                except BlockingIOError:
                    pass
                except OSError:
                    break

                if now < capture_times[idx]:
                    time.sleep(min(0.004, capture_times[idx] - now))
                    continue

                ti = _linux_tcp_telemetry(conn)
                notsent = int(ti["notsent_bytes"]) if ti is not None else 0
                unacked = int(ti["unacked"]) * int(ti["snd_mss"]) if ti is not None else max(0, fwd_bytes - acked_bytes)
                inflight = notsent + unacked

                if kind == "h264_mae" and idx > 0 and (now + inflight / max(1e4, goodput.estimate) + 0.015 > deadlines[idx]):
                    idx += 1
                    continue

                if notsent > 24_576:
                    time.sleep(0.002)
                    continue

                target_bps = _select_bitrate(kind, goodput.estimate * 8.0, inflight, overshoot)
                if isinstance(enc, RealtimeX264Encoder):
                    enc.reconfigure(target_bps)
                else:
                    enc.bit_rate = target_bps
                payload = _encode_frame(enc, video.frames[idx], idx, force_idr=(need_idr or idx % 129 == 0))
                need_idr = False
                body = _PKT_HDR.pack(idx, 1 if idx % 129 == 0 else 0, video.pts_us[idx]) + payload
                wire = len(body).to_bytes(4, "big") + body
                try:
                    conn.setblocking(True)
                    conn.sendall(wire)
                    conn.setblocking(False)
                except OSError:
                    break
                fwd_bytes += len(wire)
                target_frame_b = (target_bps / 8.0) / fps
                overshoot = 0.5 * overshoot + (len(wire) - target_frame_b)
                idx += 1

            try:
                conn.setblocking(True)
                conn.sendall(b"\x00\x00\x00\x00")
                conn.shutdown(socket.SHUT_WR)
                # Wait for final feedback & graceful close from receiver
                conn.settimeout(15.0)
                while True:
                    if not conn.recv(1024):
                        break
            except OSError:
                pass
            tcp_final = _linux_tcp_telemetry(conn)
    finally:
        if isinstance(enc, RealtimeX264Encoder):
            enc.close()

    res = {
        "kind": kind,
        "forward_application_bytes": fwd_bytes,
        "tcp_info_final": tcp_final,
    }
    write_json(output_dir / "sender.json", res)
    return res


def _spans_contiguous(spans: dict[int, bytes], total_len: int) -> bool:
    covered = 0
    for off in sorted(spans):
        if off > covered:
            return False
        covered = max(covered, off + len(spans[off]))
        if covered >= total_len:
            return True
    return covered >= total_len


def _assemble_spans(spans: dict[int, bytes], total_len: int) -> bytes:
    buf = bytearray(total_len)
    for off in sorted(spans):
        if off >= total_len:
            break
        chunk = spans[off]
        end = min(total_len, off + len(chunk))
        buf[off:end] = chunk[: end - off]
    return bytes(buf)


def run_h264_udp_receiver(
    *,
    kind: str,
    host: str,
    port: int,
    ready_file: Path,
    video_path: Path,
    delay_ms: int,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = read_prepared_metadata(video_path)
    pts_us = [int(p) for p in meta["pts_us"]]
    width, height = int(meta["width"]), int(meta["height"])
    audit = ReceiverReadAudit()
    dec = _create_decoder(kind)
    n = len(pts_us)
    frame_dur = (pts_us[1] - pts_us[0]) / 1e6 if n > 1 else 1.0 / 30.0
    capture_times = [(pts - pts_us[0]) / 1e6 for pts in pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
        sock.bind((host, port))
        sock.setblocking(False)
        bound_port = int(sock.getsockname()[1])
        write_json(ready_file, {"port": bound_port, "transport": "udp"})

        peer_addr: tuple[str, int] | None = None
        t0: float | None = None
        deadline_wait = time.monotonic() + timeout
        while peer_addr is None:
            rem = deadline_wait - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Timed out waiting for UDP PKT_HELLO")
            ready, _, _ = select.select([sock], [], [], min(0.05, rem))
            if not ready:
                continue
            raw, addr = sock.recvfrom(65535)
            pkt = UdpPacket.unpack(raw)
            if pkt.kind == PKT_HELLO:
                peer_addr = addr
                t0 = time.monotonic()
                ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, pkt.ts_us, b"").pack()
                sock.sendto(ack, peer_addr)

        assert t0 is not None
        reasm = UdpReceiverReassembler()
        rx_spans: dict[int, dict[int, bytes]] = {}
        unit_first_recv: dict[int, float] = {}
        ready_payloads: dict[int, tuple[float, int, bytes]] = {}
        decoded_frames: dict[int, tuple[np.ndarray, int, float]] = {}
        decoded_dpb: set[int] = set()
        max_decoded_fid = -1
        late_ref_window = 6
        next_disp = 0
        last_decoded = np.zeros((3, height, width), dtype=np.uint8)
        last_decoded_from: int | None = None
        displayed_rgb: list[np.ndarray] = []
        display_rows: list[dict[str, Any]] = []
        pending_reverse: list[bytes] = []
        last_pli_t = -10.0
        last_fb_t = -1.0
        used_bytes = wasted_bytes = 0
        consec_missed = 0

        def _drain_decode_up_to(limit_fid: int, cur_disp: int) -> None:
            nonlocal wasted_bytes, max_decoded_fid, last_pli_t
            now_d = time.monotonic() - t0
            for fid_k in sorted(k for k in ready_payloads if k <= limit_fid):
                _rx_t, tot_len, pay = ready_payloads.pop(fid_k)
                if fid_k <= max_decoded_fid or fid_k in decoded_dpb:
                    wasted_bytes += tot_len
                    continue
                try:
                    img = _decode_packet(dec, pay)
                except (av.FFmpegError, RuntimeError, ValueError):
                    img = None
                dec_t = time.monotonic() - t0
                if img is not None:
                    decoded_dpb.add(fid_k)
                    max_decoded_fid = max(max_decoded_fid, fid_k)
                    if fid_k >= cur_disp:
                        decoded_frames[fid_k] = (img, tot_len, dec_t)
                    else:
                        # Decoded late purely to keep H.264 DPB reference synchronized
                        wasted_bytes += tot_len
                else:
                    wasted_bytes += tot_len
                    if now_d - last_pli_t >= 1.0:
                        pending_reverse.append(_PLI_HDR.pack(b"P", fid_k))
                        last_pli_t = now_d

        while not (reasm.eos_received and next_disp >= n):
            now = time.monotonic() - t0
            if now > timeout or now > deadlines[-1] + 5.0:
                while next_disp < n:
                    displayed_rgb.append(last_decoded.copy())
                    display_rows.append({
                        "frame": next_disp,
                        "pts_us": pts_us[next_disp],
                        "capture_s": capture_times[next_disp],
                        "deadline": deadlines[next_disp],
                        "displayed_at": now,
                        "missed": True,
                        "freeze_seconds": round(frame_dur, 6),
                        "stage": 0,
                        "displayed_from": last_decoded_from,
                    })
                    next_disp += 1
                break

            select.select([sock], [], [], 0.0015)
            now = time.monotonic() - t0
            for _ in range(128):
                try:
                    raw, addr = sock.recvfrom(65535)
                except BlockingIOError:
                    break
                except OSError:
                    break
                pkt = UdpPacket.unpack(raw)
                if pkt.kind == PKT_HELLO:
                    ack = UdpPacket(PKT_HELLO_ACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, pkt.ts_us, b"").pack()
                    sock.sendto(ack, addr)
                    continue
                _, _, ready_data, _ = reasm.observe_packet(pkt, len(raw), now)
                for uid, offset, chunk in ready_data:
                    fid = uid - 1
                    if (
                        fid < next_disp - late_ref_window
                        or fid in decoded_dpb
                        or fid in ready_payloads
                        or fid in decoded_frames
                    ):
                        wasted_bytes += len(chunk)
                        continue
                    unit_first_recv.setdefault(fid, round(now, 6))
                    spans = rx_spans.setdefault(fid, {})
                    if offset in spans:
                        wasted_bytes += len(chunk)
                        continue
                    spans[offset] = chunk
                    if 0 in spans and len(spans[0]) >= _UDP_FRAME_HDR.size:
                        _fid, _flags, _pts, pay_len = _UDP_FRAME_HDR.unpack_from(spans[0], 0)
                        tot_len = _UDP_FRAME_HDR.size + pay_len
                        if pay_len >= 0 and _spans_contiguous(spans, tot_len):
                            blob = _assemble_spans(spans, tot_len)
                            del rx_spans[fid]
                            ready_payloads[fid] = (now, tot_len, blob[_UDP_FRAME_HDR.size : tot_len])

            # Decode ready frames <= next_disp in ascending DPB order
            if next_disp < n:
                _drain_decode_up_to(next_disp, next_disp)

            now = time.monotonic() - t0
            while next_disp < n and now >= deadlines[next_disp]:
                due = deadlines[next_disp]
                _drain_decode_up_to(next_disp, next_disp)
                got = False
                if next_disp in decoded_frames:
                    last_decoded, sz, _dec_t = decoded_frames.pop(next_disp)
                    last_decoded_from = next_disp
                    used_bytes += sz
                    got = True
                    consec_missed = 0
                else:
                    consec_missed += 1
                    if consec_missed >= 3 and (now - last_pli_t >= 1.0):
                        pending_reverse.append(_PLI_HDR.pack(b"P", next_disp))
                        last_pli_t = now
                displayed_rgb.append(last_decoded.copy())
                display_rows.append({
                    "frame": next_disp,
                    "pts_us": pts_us[next_disp],
                    "capture_s": capture_times[next_disp],
                    "deadline": due,
                    "displayed_at": now,
                    "missed": not got,
                    "freeze_seconds": 0.0 if got else round(frame_dur, 6),
                    "stage": 1 if got else 0,
                    "displayed_from": last_decoded_from,
                })
                next_disp += 1
                # Prune expired partial spans outside the late-reference window
                for old_fid in [f for f in rx_spans if f < next_disp - late_ref_window]:
                    wasted_bytes += sum(len(v) for v in rx_spans.pop(old_fid).values())
                    if old_fid > max_decoded_fid and (now - last_pli_t >= 1.0):
                        pending_reverse.append(_PLI_HDR.pack(b"P", old_fid))
                        last_pli_t = now
                # Decode the newly-current next_disp if buffered
                if next_disp < n:
                    _drain_decode_up_to(next_disp, next_disp)

            now = time.monotonic() - t0
            if peer_addr is not None and (
                pending_reverse or reasm.should_send_nack(now) or (now - last_fb_t >= 0.02)
            ):
                rev = pending_reverse[:4]
                del pending_reverse[:4]
                fb = reasm.build_feedback(now, rev)
                fb_pkt = UdpPacket(
                    PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(now), fb.pack()
                ).pack()
                try:
                    sock.sendto(fb_pkt, peer_addr)
                except OSError:
                    pass
                last_fb_t = now

        # Prune any undelivered/stale frames into wasted_bytes
        for spans in rx_spans.values():
            wasted_bytes += sum(len(v) for v in spans.values())
        for _rx_t, tot_len, _pay in ready_payloads.values():
            wasted_bytes += tot_len
        for _img, sz, _dec_t in decoded_frames.values():
            wasted_bytes += sz

        if peer_addr is not None:
            fb = reasm.build_feedback(time.monotonic() - t0, [])
            fb_pkt = UdpPacket(
                PKT_FEEDBACK, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(time.monotonic() - t0), fb.pack()
            ).pack()
            try:
                sock.sendto(fb_pkt, peer_addr)
            except OSError:
                pass
    finally:
        sock.close()

    np.save(output_dir / "displayed_rgb.npy", np.stack(displayed_rgb))
    audit_rep = audit.report()
    audit_zero = (
        audit_rep.get("decoder_source_pixel_reads", 0) == 0
        and audit_rep.get("sender_token_reads", 0) == 0
        and audit_rep.get("sender_reference_tensor_reads", 0) == 0
    )
    e2e_summary = summarize_e2e_latencies(display_rows, pts_us[0])
    deadline_misses = sum(1 for r in display_rows if r["missed"])
    frame_drops = sum(1 for r in display_rows if r["stage"] == 0)
    freeze_tot = round(sum(float(r.get("freeze_seconds", 0.0)) for r in display_rows), 6)
    unique_pay = min(int(reasm.rx_data_bytes), int(used_bytes + wasted_bytes))
    dup_pay = max(0, int(reasm.rx_data_bytes) - unique_pay)
    res = {
        "kind": kind,
        "mode": "live",
        "transport": "udp",
        "delay_ms": delay_ms,
        "deadline_misses": deadline_misses,
        "frame_drops": frame_drops,
        "stall_seconds": 0.0,
        "freeze_seconds": freeze_tot,
        "rx_application_bytes": int(reasm.rx_data_bytes),
        "rx_wire_bytes": int(reasm.rx_wire_bytes),
        "fec_recovered_chunks": int(reasm.fec_recovered_packets),
        "unique_payload_bytes": unique_pay,
        "late_enhancement_bytes": 0,
        "duplicate_payload_bytes": dup_pay,
        "used_for_playback_bytes": int(used_bytes),
        "wasted_bytes": int(wasted_bytes),
        "audit": audit_rep,
        "audit_zero_reads": audit_zero,
        **e2e_summary,
        "unit_first_recv": unit_first_recv,
        "playback": display_rows,
    }
    write_json(output_dir / "receiver.json", res)
    return res


def run_h264_udp_sender(
    *,
    kind: str,
    host: str,
    port: int,
    video_path: Path,
    delay_ms: int,
    initial_mbps: float,
    output_dir: Path,
    timeout: float = 180.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video = read_prepared(video_path)
    fps = round(float(video.fps))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]
    enc = _create_encoder(kind, video.width, video.height, fps, int(initial_mbps * 1e6))
    cc = UdpCongestionControl(initial_mbps, rtt_ms=35.0)
    sched = UdpSendScheduler(enable_fec=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
        sock.connect((host, port))
        sock.setblocking(False)

        # Handshake
        hello_deadline = time.monotonic() + min(15.0, timeout)
        t0: float | None = None
        last_hello = 0.0
        while t0 is None:
            now_wall = time.monotonic()
            if now_wall > hello_deadline:
                raise TimeoutError("Timed out waiting for UDP PKT_HELLO_ACK")
            if now_wall - last_hello >= 0.05:
                hpkt = UdpPacket(PKT_HELLO, TIER_BASE, 0, 0, 0, 1, 0, 0, 0, encode_ts_us(now_wall), b"H264").pack()
                try:
                    sock.send(hpkt)
                except OSError:
                    pass
                last_hello = now_wall
            ready, _, _ = select.select([sock], [], [], 0.02)
            if ready:
                try:
                    raw = sock.recv(65535)
                except OSError:
                    continue
                pkt = UdpPacket.unpack(raw)
                if pkt.kind == PKT_HELLO_ACK:
                    t0 = time.monotonic()
                    rtt_init = decode_rtt_ms(t0, pkt.ts_us)
                    if rtt_init is not None and 0.2 <= rtt_init <= 500.0:
                        cc.srtt_ms = rtt_init
                        cc.min_rtt_ms = rtt_init

        idx = 0
        fwd_bytes = 0
        skipped_frames = 0
        overshoot = 0.0
        need_idr = True
        last_pli_rx_t = -10.0
        last_pto_t = 0.0
        last_ts_t = -1.0
        eos_enqueued = False
        target_bps = int(initial_mbps * 1e6)
        unit_timings: dict[int, dict[str, Any]] = {}
        timeseries: list[dict[str, Any]] = []
        max_end = min(timeout, deadlines[-1] + 2.5)
        enc_fut: concurrent.futures.Future[tuple[int, int, bool, float, float, bytes, bool]] | None = None

        def _encode_job(fid: int, tbps: int, force_idr: bool, loss_flag: bool) -> tuple[int, int, bool, float, float, bytes, bool]:
            enc.reconfigure(tbps)
            t_e0 = time.monotonic() - t0
            pay, is_key = enc.encode(video.frames[fid], fid, force_idr=force_idr)
            t_e1 = time.monotonic() - t0
            return fid, tbps, loss_flag, t_e0, t_e1, pay, is_key

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as enc_pool:
            while not (eos_enqueued and enc_fut is None and sched.queued_bytes() == 0 and sched.inflight_bytes() == 0):
                now = time.monotonic() - t0
                if now > max_end:
                    break

                # 1. Read feedback packets
                for _ in range(32):
                    try:
                        raw = sock.recv(65535)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    pkt = UdpPacket.unpack(raw)
                    if pkt.kind != PKT_FEEDBACK:
                        continue
                    fb = FeedbackPayload.unpack(pkt.payload)
                    for rf in fb.reverse_frames:
                        if len(rf) == _PLI_HDR.size and rf.startswith(b"P") and (now - last_pli_rx_t >= 1.0):
                            need_idr = True
                            last_pli_rx_t = now
                    cc.on_feedback(fb, now, inflight_bytes=sched.inflight_bytes())
                    sched.on_feedback(fb, now, cc.srtt_ms)

                now = time.monotonic() - t0
                if now - last_pto_t >= 0.015:
                    sched.schedule_timeouts(now, cc.srtt_ms, cc.rttvar_ms)
                    last_pto_t = now

                # 1b. Harvest finished background H.264 encode without blocking pacing ticks
                if enc_fut is not None and enc_fut.done():
                    fid_d, tbps_d, loss_d, t_enc0, t_enc1, payload, is_idr = enc_fut.result()
                    enc_fut = None
                    blob = _UDP_FRAME_HDR.pack(fid_d, 1 if is_idr else 0, video.pts_us[fid_d], len(payload)) + payload
                    uid = fid_d + 1
                    sched.enqueue_data_span(
                        uid, 0, blob, tier=TIER_BASE,
                        protect_fec=(loss_d and len(blob) > MAX_CHUNK_BYTES), fec_block_k=4,
                    )
                    unit_timings[uid] = {
                        "fid": fid_d,
                        "pts_us": video.pts_us[fid_d],
                        "t_capture": round(capture_times[fid_d], 6),
                        "t_encode_start": round(t_enc0, 6),
                        "t_encode_end": round(t_enc1, 6),
                        "t_first_send": None,
                        "t_last_send": None,
                        "skipped_tx": False,
                        "bytes": len(blob),
                        "idr": bool(is_idr),
                    }
                    fwd_bytes += len(blob)
                    target_frame_b = (tbps_d / 8.0) / fps
                    overshoot = 0.5 * overshoot + (len(blob) - target_frame_b)

                # 2. Submit at most one captured frame to background encoder when idle
                if enc_fut is None and idx < n and now >= capture_times[idx]:
                    loss_active = cc.loss_ewma >= 0.025
                    wire_overhead = 1.05 * (1.25 if loss_active else 1.0)
                    bdp_bytes = cc.delivery_bps * max(0.020, cc.min_rtt_ms / 1000.0)
                    excess_inflight = max(0, sched.inflight_bytes() - round(bdp_bytes))
                    queue_backlog = sched.queued_bytes() + excess_inflight
                    ti = cc.telemetry_dict(sched.queued_bytes(), len(sched.unacked))
                    raw_bps = float(ti["delivery_rate_mbps"]) * 1_000_000.0
                    if sched.queued_bytes() > 32_768:
                        raw_bps = min(raw_bps, max(cc.delivery_bps, 0.5 * cc.pacing_bps) * 8.0)
                    est_bps = raw_bps / wire_overhead
                    drain_s = queue_backlog / max(20_000.0, cc.delivery_bps)
                    max_queue_bytes = max(24_576, round(0.14 * max(cc.delivery_bps, 0.5 * cc.pacing_bps)))
                    if (kind == "h264_mae" and idx > 0 and (now + drain_s + 0.015 > deadlines[idx])) or (
                        idx > 0 and sched.queued_bytes() > max_queue_bytes
                    ):
                        skipped_frames += 1
                        unit_timings[idx + 1] = {
                            "fid": idx, "pts_us": video.pts_us[idx], "t_capture": round(capture_times[idx], 6),
                            "skipped_tx": True, "bytes": 0, "idr": False,
                        }
                        idx += 1
                    else:
                        target_bps = _select_bitrate(kind, est_bps, queue_backlog, overshoot)
                        enc_fut = enc_pool.submit(
                            _encode_job, idx, target_bps, (need_idr or idx % 129 == 0), loss_active
                        )
                        need_idr = False
                        idx += 1

                if idx >= n and enc_fut is None and not eos_enqueued:
                    sched.enqueue_eos()
                    eos_enqueued = True

                # 3. Flush paced UDP packets
                for _ in range(16):
                    while sched._heap and sched._heap[0][-1].cancelled:
                        heapq.heappop(sched._heap)
                    if not sched._heap:
                        break
                    top_item = sched._heap[0][-1]
                    top_prio = top_item.priority
                    bypass_cc = top_prio == sched.PRIO_CTRL
                    bypass_cwnd = top_prio == sched.PRIO_RETX
                    if not cc.can_send(now, sched.inflight_bytes(), bypass_cc=bypass_cc, bypass_cwnd=bypass_cwnd):
                        break
                    item = sched.pop_next(now)
                    if item is None:
                        break
                    try:
                        sock.send(item.wire_bytes)
                    except OSError:
                        break
                    if item.pkt.kind == PKT_DATA and item.unit_id in unit_timings:
                        ut = unit_timings[item.unit_id]
                        if ut["t_first_send"] is None:
                            ut["t_first_send"] = round(now, 6)
                        ut["t_last_send"] = round(now, 6)
                    cc.on_sent(len(item.wire_bytes), now, is_retrans=item.is_retrans)
                    now = time.monotonic() - t0

                if now - last_ts_t >= 0.025:
                    timeseries.append({
                        "t": round(now, 4),
                        "target_bps": int(target_bps),
                        "pacing_bps": round(cc.pacing_bps * 8.0, 1),
                        "delivery_bps": round(cc.delivery_bps * 8.0, 1),
                        "queued_bytes": int(sched.queued_bytes()),
                        "inflight_bytes": int(sched.inflight_bytes()),
                        "srtt_ms": round(cc.srtt_ms, 2),
                        "loss_ewma": round(cc.loss_ewma, 5),
                    })
                    last_ts_t = now

                wait_s = min(0.001, max(0.0, cc._next_send_at - now)) if sched._heap else 0.001
                if wait_s > 0.00005:
                    select.select([sock], [], [], wait_s)

        # Wait briefly for EOS delivery feedback if needed
        drain_end = time.monotonic() + 0.35
        while time.monotonic() < drain_end:
            ready, _, _ = select.select([sock], [], [], 0.02)
            if not ready:
                break
            try:
                raw = sock.recv(65535)
                pkt = UdpPacket.unpack(raw)
                if pkt.kind == PKT_FEEDBACK:
                    fb = FeedbackPayload.unpack(pkt.payload)
                    now = time.monotonic() - t0
                    cc.on_feedback(fb, now, inflight_bytes=sched.inflight_bytes())
                    sched.on_feedback(fb, now, cc.srtt_ms)
            except OSError:
                break
    finally:
        sock.close()
        if isinstance(enc, RealtimeX264Encoder):
            enc.close()

    res = {
        "kind": kind,
        "mode": "live",
        "transport": "udp",
        "forward_application_bytes": int(fwd_bytes),
        "skipped_frames": int(skipped_frames),
        "cc_telemetry": cc.telemetry_dict(sched.queued_bytes(), len(sched.unacked)),
        "unit_timings": list(unit_timings.values()),
        "timeseries": timeseries,
    }
    write_json(output_dir / "sender.json", res)
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="role", required=True)
    for role in ("receiver", "sender", "udp-receiver", "udp-sender"):
        sp = sub.add_parser(role)
        kinds = ("h264_mae", "h264_webrtc_gcc") if role.startswith("udp-") else ("h264_mae", "h264_webrtc_gcc", "h265_ll")
        sp.add_argument("--kind", choices=kinds, required=True)
        sp.add_argument("--host", default="127.0.0.1")
        sp.add_argument("--port", type=int, default=0)
        sp.add_argument("--video", type=Path, required=True)
        sp.add_argument("--delay-ms", type=int, required=True)
        sp.add_argument("--output", type=Path, required=True)
        sp.add_argument("--timeout", type=float, default=180.0)
        if role in ("receiver", "udp-receiver"):
            sp.add_argument("--ready-file", type=Path, required=True)
        else:
            sp.add_argument("--initial-mbps", type=float, default=3.0)
    args = p.parse_args()
    if args.role == "receiver":
        run_traditional_receiver(
            kind=args.kind, host=args.host, port=args.port, ready_file=args.ready_file,
            video_path=args.video, delay_ms=args.delay_ms, output_dir=args.output, timeout=args.timeout,
        )
    elif args.role == "sender":
        run_traditional_sender(
            kind=args.kind, host=args.host, port=args.port, video_path=args.video,
            delay_ms=args.delay_ms, initial_mbps=args.initial_mbps, output_dir=args.output, timeout=args.timeout,
        )
    elif args.role == "udp-receiver":
        run_h264_udp_receiver(
            kind=args.kind, host=args.host, port=args.port, ready_file=args.ready_file,
            video_path=args.video, delay_ms=args.delay_ms, output_dir=args.output, timeout=args.timeout,
        )
    else:
        run_h264_udp_sender(
            kind=args.kind, host=args.host, port=args.port, video_path=args.video,
            delay_ms=args.delay_ms, initial_mbps=args.initial_mbps, output_dir=args.output, timeout=args.timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
