"""Local ffmpeg H.265/HEVC ladder, HEVC-LL, and annotated libaom-av1 SVC encoders for ATS-UE."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.media import PreparedVideo, write_json
from adaptivetokstream.metrics import QualityMetrics
from benchmarks.baselines.abr import SegmentManifest, SegmentRep

HEVC_LADDER_KBPS = (800, 1600, 3200, 6400, 12000)
SWIFT_HEVC_LADDER_5_KBPS = (1000, 5000, 8000, 12000, 16000)
SWIFT_HEVC_LADDER_6_KBPS = (1000, 3000, 5000, 8000, 12000, 16000)


def _encode_decode_clip(
    frames_chw: np.ndarray,
    fps: float,
    codec_args: list[str],
    container: str,
) -> tuple[int, np.ndarray]:
    """Encode RGB24 uint8 ``(T, 3, H, W)`` via ffmpeg and decode back to ``(T, 3, H, W)``."""
    t, _, h, w = frames_chw.shape
    hwc = np.ascontiguousarray(frames_chw.transpose(0, 2, 3, 1))
    with tempfile.TemporaryDirectory(prefix="ats-ffmpeg-") as tmp:
        bitstream = Path(tmp) / f"seg.{container}"
        enc_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
            *codec_args, str(bitstream),
        ]
        subprocess.run(enc_cmd, input=hwc.tobytes(), check=True)
        size_bytes = bitstream.stat().st_size

        dec_cmd = [
            "ffmpeg", "-loglevel", "error", "-i", str(bitstream),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        raw = subprocess.run(dec_cmd, check=True, stdout=subprocess.PIPE).stdout
        recon_hwc = np.frombuffer(raw, dtype=np.uint8).reshape(t, h, w, 3)
        return size_bytes, np.ascontiguousarray(recon_hwc.transpose(0, 3, 1, 2))


def _score_frames(ref: np.ndarray, recon: np.ndarray, metrics: QualityMetrics) -> dict[str, float]:
    rows = metrics.frames(ref, recon)
    return {
        "psnr_db": float(np.mean([r["psnr"] for r in rows])),
        "lpips": float(np.mean([r.get("lpips", 0.0) for r in rows])),
        "dists": float(np.mean([r.get("dists", 0.0) for r in rows])),
        "ms_ssim": float(np.mean([r.get("ms_ssim", 0.0) for r in rows])),
    }


def build_vod_ladder(
    video: PreparedVideo,
    output: Path,
    metrics: QualityMetrics,
    *,
    family: str = "hevc_swift5",
    segment_frames: int = 150,
) -> list[SegmentManifest]:
    """Encode and cache an authentic HEVC VOD segment ladder.

    Supported families:
    - ``hevc_swift5``: Swift NSDI'22 listed 5-rung ladder (1, 5, 8, 12, 16 Mbps), ``-preset fast -g 30``.
    - ``hevc_swift6``: 6-rung sensitivity ladder (1, 3, 5, 8, 12, 16 Mbps), ``-preset fast -g 30``.
    - ``hevc``: Legacy 5-rung ladder (0.8, 1.6, 3.2, 6.4, 12 Mbps), ``-preset fast -g 30``.
    """
    if family == "av1_svc":
        raise ValueError(
            "Fake independent-AV1 delta SVC has been removed. Use authentic HM-SHM SHVC "
            "(third_party/swift/baselines/shvc) for Grad."
        )
    ladder_map = {
        "hevc": HEVC_LADDER_KBPS,
        "hevc_swift5": SWIFT_HEVC_LADDER_5_KBPS,
        "hevc_swift6": SWIFT_HEVC_LADDER_6_KBPS,
    }
    if family not in ladder_map:
        raise ValueError(f"unsupported VOD ladder family: {family}")

    manifest_path = output / f"{family}_seg{segment_frames}_ladder.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_bytes())
        return [
            SegmentManifest(
                s["index"], s["duration_s"], s["frames"],
                tuple(SegmentRep(**r) for r in s["reps"]),
            )
            for s in data["segments"]
        ]

    fps = float(video.fps)
    ladder = ladder_map[family]
    segments: list[SegmentManifest] = []
    for seg_idx, start in enumerate(range(0, len(video.frames), segment_frames)):
        chunk = video.frames[start : start + segment_frames]
        reps: list[SegmentRep] = []
        for lvl, kbps in enumerate(ladder):
            args = [
                "-c:v", "libx265", "-preset", "fast", "-g", "30", "-pix_fmt", "yuv420p",
                "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.25)}k",
                "-bufsize", f"{kbps * 2}k", "-x265-params", "log-level=error:keyint=30:min-keyint=30",
            ]
            nbytes, recon = _encode_decode_clip(chunk, fps, args, "mp4")
            q = _score_frames(chunk, recon, metrics)
            utility = q["psnr_db"]
            reps.append(SegmentRep(
                level=lvl, bytes=nbytes, psnr_db=q["psnr_db"],
                lpips=q["lpips"], dists=q["dists"], ms_ssim=q["ms_ssim"], utility=utility,
            ))
        segments.append(SegmentManifest(
            index=seg_idx, duration_s=len(chunk) / fps, frames=len(chunk), reps=tuple(reps),
        ))

    output.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "family": family,
        "segment_frames": segment_frames,
        "ladder_kbps": list(ladder),
        "annotation": f"Authentic libx265 -preset fast -g 30 VOD ladder ({family})",
        "segments": [
            {
                "index": s.index,
                "duration_s": s.duration_s,
                "frames": s.frames,
                "reps": [
                    {
                        "level": r.level, "bytes": r.bytes, "psnr_db": r.psnr_db,
                        "lpips": r.lpips, "dists": r.dists, "ms_ssim": r.ms_ssim, "utility": r.utility,
                    }
                    for r in s.reps
                ],
            }
            for s in segments
        ],
    }
    write_json(manifest_path, payload)
    return segments


def run_hevc_ll(
    video: PreparedVideo,
    target_kbps: int,
    metrics: QualityMetrics,
    *,
    use_nvenc: bool = False,
) -> dict[str, Any]:
    """Run B6 (HEVC-LL): low-latency zerolatency CBR H.265 encoding & quality scoring."""
    fps = float(video.fps)
    if use_nvenc:
        args = [
            "-c:v", "hevc_nvenc", "-preset", "p1", "-tune", "ull", "-rc", "cbr",
            "-b:v", f"{target_kbps}k", "-maxrate", f"{target_kbps}k",
            "-bufsize", f"{max(200, target_kbps // 2)}k", "-pix_fmt", "yuv420p",
        ]
    else:
        args = [
            "-c:v", "libx265", "-preset", "veryfast", "-tune", "zerolatency",
            "-pix_fmt", "yuv420p", "-b:v", f"{target_kbps}k",
            "-maxrate", f"{target_kbps}k", "-bufsize", f"{max(200, target_kbps // 2)}k",
            "-x265-params", "log-level=error:vbv-maxrate=" + str(target_kbps),
        ]
    nbytes, recon = _encode_decode_clip(video.frames, fps, args, "mp4")
    q = _score_frames(video.frames, recon, metrics)
    return {
        "codec": "hevc_nvenc" if use_nvenc else "libx265_zerolatency",
        "target_kbps": target_kbps,
        "achieved_kbps": nbytes * 8.0 / (len(video.frames) / fps) / 1000.0,
        "forward_bytes": nbytes,
        "frames": len(video.frames),
        "actual_displayed_quality": {
            "pooled_psnr": q["psnr_db"],
            "lpips": q["lpips"],
            "dists": q["dists"],
            "ms_ssim": q["ms_ssim"],
        },
    }
