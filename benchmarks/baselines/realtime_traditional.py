"""Real-time stateful H.264 (MAE-style) and H.265 (zerolatency) baselines for Level 1 and Kernel TCP."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import struct
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from adaptivetokstream.media import PreparedVideo, read_prepared, write_json
from adaptivetokstream.metrics import QualityMetrics, aggregate_quality
from adaptivetokstream.network import BandwidthTrace, ThroughputEstimator, TraceLink
from adaptivetokstream.socket_runtime import _linux_tcp_telemetry
from benchmarks.dynamic_eval_common import cached_ref_yuv, compute_vmaf_cached

ROOT = Path(__file__).resolve().parents[2]
SWIFT_ROOT = ROOT / "third_party/swift"
_PKT_HDR = struct.Struct(">IBQ")  # frame_id (u32), flags (u8: bit0=idr), pts_us (u64)
_FEEDBACK_HDR = struct.Struct(">IQd")  # last_rx_frame (u32), rx_bytes (u64), goodput_bps (f64)


def _create_encoder(kind: str, width: int, height: int, fps: int, bitrate_bps: int) -> av.CodecContext:
    codec_name = "libx264" if kind == "h264_mae" else "libx265"
    enc = av.CodecContext.create(codec_name, "w")
    enc.width = width
    enc.height = height
    enc.pix_fmt = "yuv420p"
    enc.time_base = Fraction(1, fps)
    enc.framerate = Fraction(fps, 1)
    enc.gop_size = 65
    enc.bit_rate = int(bitrate_bps)
    if kind == "h264_mae":
        enc.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "rc-lookahead": "0",
            "bframes": "0",
        }
    else:
        enc.options = {
            "preset": "ultrafast",
            "tune": "zerolatency",
            "x265-params": "log-level=error:rc-lookahead=0:bframes=0:scenecut=0",
        }
    enc.open()
    return enc


def _create_decoder(kind: str) -> av.CodecContext:
    codec_name = "h264" if kind == "h264_mae" else "hevc"
    dec = av.CodecContext.create(codec_name, "r")
    dec.open()
    return dec


def _encode_frame(enc: av.CodecContext, rgb_chw: np.ndarray, idx: int, *, force_idr: bool) -> bytes:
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
        tau_s = 0.25
        drain_penalty_bps = 1.2 * (max(0.0, inflight_bytes + 0.5 * max(0.0, overshoot_bytes)) * 8.0 / tau_s)
        target = 0.88 * goodput_bps - drain_penalty_bps
    else:
        # H265-LL-Dynamic causal EWMA goodput target rate
        target = 0.85 * goodput_bps
    return int(max(min_bps, min(max_bps, target)))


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
    fps = int(round(float(video.fps)))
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
    prev_target_bytes = (initial_mbps * 1e6 / 8.0) / fps
    last_goodput_obs_t = 0.0
    arrived_queue: list[tuple[int, float, int, bytes, float]] = []

    # Causal frame-by-frame simulation synced to capture clock
    for i in range(n):
        t_cap = capture_times[i]
        due = deadlines[i]
        inflight = max(0.0, link.available_at - t_cap) * goodput.estimate
        # Proactive skip for H264-MAE if inflight queue already exceeds remaining deadline
        est_arrival_if_sent = max(t_cap, link.available_at) + rtt_ms / 2000.0
        if kind == "h264_mae" and i > 0 and est_arrival_if_sent + 0.012 > due:
            need_idr = True
            # Drain any packets ready before `due`
            pass_bytes = 0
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
                pass_bytes += sz
            displayed_rgb.append(last_decoded_rgb.copy())
            display_rows.append({
                "frame": i, "capture_s": t_cap, "deadline": due, "displayed_at": due,
                "missed": True, "skipped_tx": True, "bytes": 0, "stage": 0,
            })
            ts_series.append({"t": t_cap, "send_bps": 0.0, "queue_bytes": inflight, "est_bps": goodput.estimate * 8.0})
            continue

        target_bps = _select_bitrate(kind, goodput.estimate * 8.0, int(inflight), overshoot_bytes)
        enc.bit_rate = target_bps
        t_enc0 = time.perf_counter()
        payload = _encode_frame(enc, video.frames[i], i, force_idr=(need_idr or i % 65 == 0))
        t_enc_s = time.perf_counter() - t_enc0
        need_idr = False
        pkt_bytes = len(payload) + 17  # 4B frame + 13B RTP/PKT header parity
        fwd_bytes += pkt_bytes
        target_frame_bytes = (target_bps / 8.0) / fps
        overshoot_bytes = 0.5 * overshoot_bytes + (pkt_bytes - target_frame_bytes)
        prev_target_bytes = target_frame_bytes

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
            fid, t_arr, sz, pay, item_due = item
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
                    if fid == i:
                        need_idr = True
            else:
                still_pending.append(item)
        arrived_queue = still_pending

        if not got_this:
            need_idr = True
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

    # Any packets left undelivered after session end count as wasted
    wasted_bytes += sum(item[2] for item in arrived_queue)

    if dump_dir is not None and dump_frames:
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
                except (socket.timeout, TimeoutError):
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
                    fid, flags, _pts = _PKT_HDR.unpack_from(msg, 0)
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
    fps = int(round(float(video.fps)))
    n = len(video.pts_us)
    capture_times = [(pts - video.pts_us[0]) / 1e6 for pts in video.pts_us]
    deadlines = [t + delay_ms / 1000.0 for t in capture_times]
    enc = _create_encoder(kind, video.width, video.height, fps, int(initial_mbps * 1e6))
    goodput = ThroughputEstimator(initial_mbps * 125_000, alpha=0.3)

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
                need_idr = True
                idx += 1
                continue

            if notsent > 24_576:
                time.sleep(0.002)
                continue

            target_bps = _select_bitrate(kind, goodput.estimate * 8.0, inflight, overshoot)
            enc.bit_rate = target_bps
            payload = _encode_frame(enc, video.frames[idx], idx, force_idr=(need_idr or idx % 65 == 0))
            need_idr = False
            body = _PKT_HDR.pack(idx, 1 if idx % 65 == 0 else 0, video.pts_us[idx]) + payload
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

    res = {
        "kind": kind,
        "forward_application_bytes": fwd_bytes,
        "tcp_info_final": tcp_final,
    }
    write_json(output_dir / "sender.json", res)
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="role", required=True)
    for role in ("receiver", "sender"):
        sp = sub.add_parser(role)
        sp.add_argument("--kind", choices=("h264_mae", "h265_ll"), required=True)
        sp.add_argument("--host", default="127.0.0.1")
        sp.add_argument("--port", type=int, default=0)
        sp.add_argument("--video", type=Path, required=True)
        sp.add_argument("--delay-ms", type=int, required=True)
        sp.add_argument("--output", type=Path, required=True)
        sp.add_argument("--timeout", type=float, default=180.0)
        if role == "receiver":
            sp.add_argument("--ready-file", type=Path, required=True)
        else:
            sp.add_argument("--initial-mbps", type=float, default=3.0)
    args = p.parse_args()
    if args.role == "receiver":
        run_traditional_receiver(
            kind=args.kind, host=args.host, port=args.port, ready_file=args.ready_file,
            video_path=args.video, delay_ms=args.delay_ms, output_dir=args.output, timeout=args.timeout,
        )
    else:
        run_traditional_sender(
            kind=args.kind, host=args.host, port=args.port, video_path=args.video,
            delay_ms=args.delay_ms, initial_mbps=args.initial_mbps, output_dir=args.output, timeout=args.timeout,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
