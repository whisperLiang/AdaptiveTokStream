"""Deterministic VOD ABR simulators (B1: BOLA, B2: Pensieve-MPC, B3: BOLA-FS, B4: Grad-SVC).

All baselines replay the exact same frozen ``BandwidthTrace`` objects and RTT model
used by ``adaptivetokstream.simulator`` so QoE, stall, and bitrate-switch metrics
are directly comparable on the same trace panel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from adaptivetokstream.network import BandwidthTrace


@dataclass(frozen=True, slots=True)
class SegmentRep:
    """One encoded representation (bitrate rung or cumulative SVC layer) of a segment."""

    level: int
    bytes: int
    psnr_db: float
    lpips: float
    dists: float
    ms_ssim: float
    utility: float  # higher-is-better scalar utility for ABR selection


@dataclass(frozen=True, slots=True)
class SegmentManifest:
    """All available representations for a single VOD segment."""

    index: int
    duration_s: float
    frames: int
    reps: tuple[SegmentRep, ...]  # ordered lowest -> highest quality


@dataclass(slots=True)
class SegmentOutcome:
    index: int
    frames: int
    level: int
    bytes_downloaded: int
    stall_s: float
    download_s: float
    psnr_db: float
    lpips: float
    dists: float
    ms_ssim: float
    upgraded: bool = False


def _download(trace: BandwidthTrace, size_bytes: int, start_s: float, rtt_ms: float) -> float:
    """Return completion time in seconds for transferring ``size_bytes`` over ``trace``."""
    return trace.finish(max(1, size_bytes), start_s) + rtt_ms / 1000.0


def _harmonic_mean(samples: list[float]) -> float:
    if not samples:
        return 0.0
    return len(samples) / sum(1.0 / max(1e-6, s) for s in samples)


def _bola_params(segments: list[SegmentManifest], buffer_max_s: float, gamma_p: float = 5.0) -> tuple[float, float]:
    reps = segments[0].reps
    v_min = reps[0].utility
    v_max = reps[-1].utility
    seg_dur = segments[0].duration_s
    q_max = max(2.0, buffer_max_s / seg_dur)
    denom = max(1e-6, v_max - v_min + gamma_p * seg_dur)
    v_param = (q_max - 1.0) / denom
    # Normalize utility offset so lowest rung has utility >= 0
    return v_param, gamma_p * seg_dur


def _bola_choose(seg: SegmentManifest, buffer_s: float, v_param: float, gamma_p: float) -> int:
    q = buffer_s / max(1e-6, seg.duration_s)
    best_idx = 0
    best_score = -math.inf
    v0 = seg.reps[0].utility
    for idx, rep in enumerate(seg.reps):
        size_mb = max(1e-6, rep.bytes / 125_000.0)
        score = (v_param * ((rep.utility - v0) + gamma_p) - q) / size_mb
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def _mpc_choose(
    segments: list[SegmentManifest],
    idx: int,
    buffer_s: float,
    est_bps: float,
    rtt_ms: float,
    last_level: int,
    horizon: int = 3,
    rebuf_penalty: float = 4.3,
    smooth_penalty: float = 0.25,
) -> int:
    """Robust-MPC / Pensieve-style lookahead ABR over ``horizon`` segments."""
    end = min(len(segments), idx + horizon)
    n_levels = len(segments[idx].reps)
    best_first = 0
    best_score = -math.inf
    # Beam over horizon for fast exact lookahead
    beam: list[tuple[float, float, int, int | None]] = [(0.0, buffer_s, last_level, None)]
    for pos in range(idx, end):
        seg = segments[pos]
        nxt: list[tuple[float, float, int, int | None]] = []
        for score, buf, prev_lvl, first in beam:
            for lvl in range(n_levels):
                rep = seg.reps[lvl]
                dl = rep.bytes / max(1e3, est_bps) + rtt_ms / 1000.0
                stall = max(0.0, dl - buf)
                new_buf = max(0.0, buf - dl) + seg.duration_s
                switch = abs(rep.utility - seg.reps[prev_lvl].utility)
                val = score + rep.utility - rebuf_penalty * stall - smooth_penalty * switch
                nxt.append((val, new_buf, lvl, lvl if first is None else first))
        beam = sorted(nxt, key=lambda x: -x[0])[:16]
    if beam and beam[0][3] is not None:
        best_first = beam[0][3]
        best_score = beam[0][0]
    _ = best_score
    return best_first


def _waterfill_enhance(
    segments: list[SegmentManifest],
    outcomes: list[SegmentOutcome],
    buffered: list[tuple[int, float]],
    trace: BandwidthTrace,
    *,
    now: float,
    buffer_s: float,
    est_bps: float,
    total_bytes: int,
    rtt_ms: float,
    safe_buf: float,
    next_idx: int,
    tput_samples: list[float],
    is_drain: bool = False,
) -> tuple[float, float, float, int]:
    """Smoothness-aware layered waterfill upgrade with harmonic-mean protection."""
    active = [(idx, pt) for idx, pt in buffered if pt > now + 0.15]
    n_tot = max(1, len(segments))
    while active:
        eff_bps = min(est_bps, _harmonic_mean(tput_samples[-5:])) if tput_samples else est_bps
        next_base_dl = (
            segments[next_idx].reps[0].bytes / max(1e3, eff_bps) + rtt_ms / 1000.0
            if next_idx < len(segments) else 0.0
        )
        min_post_buf = 0.5 if is_drain else max(safe_buf, next_base_dl + 1.5)
        if buffer_s < min_post_buf:
            break

        eligible: list[tuple[float, float, int, float, int, int, Any]] = []
        for b_idx, play_at in active:
            out = outcomes[b_idx]
            b_seg = segments[b_idx]
            if out.level >= len(b_seg.reps) - 1:
                continue
            cur_rep = b_seg.reps[out.level]
            nxt_rep = b_seg.reps[out.level + 1]
            xfer = max(1, nxt_rep.bytes - cur_rep.bytes)
            dl_est = xfer / max(1e3, eff_bps) + rtt_ms / 1000.0
            if now + dl_est >= play_at - 0.15 or buffer_s - dl_est < min_post_buf:
                continue
            u_old, u_new = cur_rep.utility, nxt_rep.utility
            d_smooth = 0.0
            for nbr in (b_idx - 1, b_idx + 1):
                if 0 <= nbr < len(outcomes):
                    d_smooth += abs(u_new - outcomes[nbr].psnr_db) - abs(u_old - outcomes[nbr].psnr_db)
            net_qoe = (u_new - u_old) / n_tot - d_smooth / max(1, n_tot - 1)
            eligible.append((net_qoe, net_qoe / xfer, b_idx, play_at, out.level + 1, xfer, nxt_rep))

        if not eligible:
            break

        positive = [c for c in eligible if c[0] > 1e-6]
        if positive:
            _, _, b_idx, play_at, target_lvl, xfer, target_rep = max(positive, key=lambda c: c[1])
        else:
            min_lvl = min(outcomes[c[2]].level for c in eligible)
            plateau = [c for c in eligible if outcomes[c[2]].level == min_lvl]
            plateau_dl = sum(c[5] for c in plateau) / max(1e3, eff_bps) + len(plateau) * (rtt_ms / 1000.0)
            if plateau_dl > max(0.0, buffer_s - min_post_buf) * 1.15:
                break
            if not (next_idx < len(segments) or len(plateau) == len(eligible)):
                break
            _, _, b_idx, play_at, target_lvl, xfer, target_rep = min(plateau, key=lambda c: c[3])

        up_done = _download(trace, xfer, now, rtt_ms)
        up_s = max(1e-6, up_done - now)
        sample_bps = xfer / up_s
        tput_samples.append(sample_bps)
        est_bps = 0.5 * est_bps + 0.5 * sample_bps
        buffer_s = max(0.0, buffer_s - up_s)
        now = up_done
        total_bytes += xfer
        if up_done < play_at:
            out = outcomes[b_idx]
            out.level = target_lvl
            out.bytes_downloaded += xfer
            out.psnr_db = target_rep.psnr_db
            out.lpips = target_rep.lpips
            out.dists = target_rep.dists
            out.ms_ssim = target_rep.ms_ssim
            out.upgraded = True
        active = [(idx, pt) for idx, pt in active if pt > now + 0.15]
    return now, buffer_s, est_bps, total_bytes


def simulate_vod_abr(
    segments: list[SegmentManifest],
    trace: BandwidthTrace,
    *,
    strategy: str,
    rtt_ms: float = 40.0,
    buffer_max_s: float = 30.0,
    init_buffer_s: float = 2.0,
    layered_delta: bool = False,
    trace_mean_mbps: float | None = None,
) -> dict[str, Any]:
    """Run ``bola``, ``bola_fs``, ``robust_mpc``, ``grad``, or ``swift_waterfill`` over ``segments``."""
    if strategy not in ("bola", "bola_fs", "robust_mpc", "pensieve_mpc", "grad", "swift_waterfill"):
        raise ValueError(f"unsupported ABR strategy: {strategy}")
    v_param, gamma_p = _bola_params(segments, buffer_max_s)
    now = 0.0
    buffer_s = 0.0
    total_stall = 0.0
    total_bytes = 0
    est_bps = 375_000.0  # 3 Mbps initial estimate
    tput_samples: list[float] = []
    last_level = 0
    outcomes: list[SegmentOutcome] = []
    # Queue of buffered segments eligible for replacement (BOLA-FS) or layer enhancement (Grad/Waterfill)
    buffered: list[tuple[int, float]] = []  # (segment_index, playout_time)
    playout_cursor = init_buffer_s

    for i, seg in enumerate(segments):
        # Pace if buffer is full
        if buffer_s >= buffer_max_s:
            wait = buffer_s - buffer_max_s + seg.duration_s * 0.5
            now += wait
            buffer_s = max(0.0, buffer_s - wait)

        safe_buf = max(4.0, 1.5 * seg.duration_s)
        eff_bps = min(est_bps, _harmonic_mean(tput_samples[-5:])) if tput_samples else est_bps
        if strategy in ("bola", "bola_fs"):
            lvl = _bola_choose(seg, buffer_s, v_param, gamma_p)
        elif strategy in ("robust_mpc", "pensieve_mpc"):
            lvl = _mpc_choose(segments, i, buffer_s, est_bps, rtt_ms, last_level)
        elif strategy == "swift_waterfill":
            lvl = 0
            if i > 0 and tput_samples and buffer_s >= safe_buf + 0.5 * seg.duration_s:
                max_k = min(len(seg.reps) - 1, outcomes[i - 1].level + 1)
                for k in range(1, max_k + 1):
                    dl_est = seg.reps[k].bytes / max(1e3, eff_bps) + rtt_ms / 1000.0
                    if dl_est <= 0.55 * seg.duration_s and buffer_s - dl_est >= safe_buf:
                        lvl = k
                    else:
                        break
        else:  # grad: always fetch base layer first; enhance buffered segments when healthy
            lvl = 0 if buffer_s < 2.0 * seg.duration_s else min(
                len(seg.reps) - 1, _bola_choose(seg, buffer_s, v_param, gamma_p),
            )

        rep = seg.reps[lvl]
        done = _download(trace, rep.bytes, now, rtt_ms)
        dl_s = max(1e-6, done - now)
        sample_bps = rep.bytes / dl_s
        tput_samples.append(sample_bps)
        est_bps = 0.5 * est_bps + 0.5 * sample_bps
        stall = max(0.0, dl_s - buffer_s) if i > 0 else max(0.0, dl_s - init_buffer_s)
        total_stall += stall
        buffer_s = max(0.0, buffer_s - dl_s) + seg.duration_s
        now = done
        total_bytes += rep.bytes
        last_level = lvl
        play_at = max(playout_cursor, now)
        playout_cursor = play_at + seg.duration_s
        outcomes.append(SegmentOutcome(
            i, seg.frames, lvl, rep.bytes, stall, dl_s,
            rep.psnr_db, rep.lpips, rep.dists, rep.ms_ssim,
        ))
        buffered.append((i, play_at))

        # Segment replacement (BOLA-FS: re-download full higher rep) or layer enhancement (Grad/Waterfill)
        if strategy == "swift_waterfill" and buffer_s >= safe_buf:
            now, buffer_s, est_bps, total_bytes = _waterfill_enhance(
                segments, outcomes, buffered, trace,
                now=now, buffer_s=buffer_s, est_bps=est_bps,
                total_bytes=total_bytes, rtt_ms=rtt_ms, safe_buf=safe_buf,
                next_idx=i + 1, tput_samples=tput_samples, is_drain=False,
            )
            buffered = [(idx, pt) for idx, pt in buffered if pt > now + 0.15]
        elif strategy in ("bola_fs", "grad") and buffer_s >= 3.0 * seg.duration_s:
            buffered = [(idx, pt) for idx, pt in buffered if pt > now + 0.2]
            for b_idx, b_play_at in buffered:
                out = outcomes[b_idx]
                b_seg = segments[b_idx]
                if out.level >= len(b_seg.reps) - 1:
                    continue
                target_lvl = out.level + 1
                target_rep = b_seg.reps[target_lvl]
                xfer = (
                    max(1, target_rep.bytes - b_seg.reps[out.level].bytes)
                    if (strategy == "grad" and layered_delta) else target_rep.bytes
                )
                est_finish = now + xfer / max(1e3, est_bps) + rtt_ms / 1000.0
                if est_finish >= b_play_at - 0.15:
                    continue
                up_done = _download(trace, xfer, now, rtt_ms)
                if up_done < b_play_at:
                    up_s = max(1e-6, up_done - now)
                    est_bps = 0.5 * est_bps + 0.5 * (xfer / up_s)
                    buffer_s = max(0.0, buffer_s - up_s)
                    now = up_done
                    total_bytes += xfer
                    out.level = target_lvl
                    out.bytes_downloaded += xfer
                    out.psnr_db = target_rep.psnr_db
                    out.lpips = target_rep.lpips
                    out.dists = target_rep.dists
                    out.ms_ssim = target_rep.ms_ssim
                    out.upgraded = True
                    break

    if strategy == "swift_waterfill" and segments and buffered:
        now, buffer_s, est_bps, total_bytes = _waterfill_enhance(
            segments, outcomes, buffered, trace,
            now=now, buffer_s=buffer_s, est_bps=est_bps,
            total_bytes=total_bytes, rtt_ms=rtt_ms, safe_buf=0.5,
            next_idx=len(segments), tput_samples=tput_samples, is_drain=True,
        )

    return _summarize_outcomes(
        outcomes, strategy, total_stall, total_bytes, init_buffer_s, trace_mean_mbps=trace_mean_mbps,
    )


def _summarize_outcomes(
    outcomes: list[SegmentOutcome],
    strategy: str,
    total_stall: float,
    total_bytes: int,
    init_buffer_s: float,
    *,
    trace_mean_mbps: float | None = None,
) -> dict[str, Any]:
    total_frames = sum(o.frames for o in outcomes)
    weights = np.array([o.frames for o in outcomes], dtype=np.float64)
    w_sum = max(1.0, float(weights.sum()))
    mean_psnr = float(np.sum(weights * np.array([o.psnr_db for o in outcomes])) / w_sum)
    # Also compute MSE-pooled PSNR for direct apples-to-apples comparison with neural evaluation.
    seg_mse = np.power(10.0, -np.array([o.psnr_db for o in outcomes]) / 10.0)
    pooled_mse = float(np.sum(weights * seg_mse) / w_sum)
    pooled_psnr = float(-10.0 * math.log10(max(1e-12, pooled_mse)))
    mean_lpips = float(np.sum(weights * np.array([o.lpips for o in outcomes])) / w_sum)
    mean_dists = float(np.sum(weights * np.array([o.dists for o in outcomes])) / w_sum)
    mean_msssim = float(np.sum(weights * np.array([o.ms_ssim for o in outcomes])) / w_sum)
    changes = [abs(outcomes[k].psnr_db - outcomes[k - 1].psnr_db) for k in range(1, len(outcomes))]
    nominal_dur = total_frames / 30.0
    total_time = nominal_dur + total_stall
    actual_sent_mbps = total_bytes * 8.0 / max(1e-6, nominal_dur) / 1e6
    hist: dict[str, int] = {}
    for o in outcomes:
        k = str(o.level + 1)
        hist[k] = hist.get(k, 0) + o.frames
    hist_frac = {k: round(v / max(1, total_frames), 4) for k, v in sorted(hist.items(), key=lambda kv: int(kv[0]))}
    return {
        "strategy": strategy,
        "frames": total_frames,
        "segments": len(outcomes),
        "actual_displayed_quality": {
            "pooled_psnr": pooled_psnr,
            "mean_frame_psnr": mean_psnr,
            "lpips": mean_lpips,
            "dists": mean_dists,
            "ms_ssim": mean_msssim,
        },
        "mean_quality_change_db": float(np.mean(changes)) if changes else 0.0,
        "deadline_miss_rate": 0.0,
        "frame_drop_rate": 0.0,
        "stall_seconds": total_stall,
        "rebuffer_ratio": total_stall / max(1e-6, nominal_dur),
        "freeze_seconds": total_stall,
        "freeze_ratio": total_stall / max(1e-6, total_time),
        "playback_fps": total_frames / max(1e-6, total_time),
        "stall_events_200ms": sum(1 for o in outcomes if o.stall_s >= 0.2),
        "latency_ms_p50": init_buffer_s * 1000.0,
        "latency_ms_p95": init_buffer_s * 1000.0,
        "forward_bytes": total_bytes,
        "actual_sent_mbps": round(actual_sent_mbps, 4),
        "bandwidth_utilization": (
            round(actual_sent_mbps / trace_mean_mbps, 4)
            if (trace_mean_mbps and trace_mean_mbps > 0) else None
        ),
        "displayed_stage_histogram": hist_frac,
        "upgraded_segments": sum(1 for o in outcomes if o.upgraded),
    }
