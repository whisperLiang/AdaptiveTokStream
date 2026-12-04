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
AV1_SVC_LADDER_KBPS = (1000, 2500, 6000)
AV1_SVC_ANNOTATION = (
    "Local ffmpeg libaom-av1 3-layer scalable ladder substitute for SHVC (B4: Grad); "
    "explicitly annotated in paper tables."
)


def _encode_decode_clip(
    frames: np.ndarray,
    fps: float,
    codec_args: list[str],
    container: str,
) -> tuple[int, np.ndarray]:
    """Encode RGB24 uint8 ``(T, H, W, 3)`` via ffmpeg and decode back to RGB24 uint8."""
    t, h, w, _ = frames.shape
    with tempfile.TemporaryDirectory(prefix="ats-ffmpeg-") as tmp:
        bitstream = Path(tmp) / f"seg.{container}"
        enc_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
            *codec_args, str(bitstream),
        ]
        subprocess.run(enc_cmd, input=frames.tobytes(), check=True)
        size_bytes = bitstream.stat().st_size

        dec_cmd = [
            "ffmpeg", "-loglevel", "error", "-i", str(bitstream),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
        raw = subprocess.run(dec_cmd, check=True, stdout=subprocess.PIPE).stdout
        recon = np.frombuffer(raw, dtype=np.uint8).reshape(t, h, w, 3).copy()
        return size_bytes, recon


def _score_frames(ref: np.ndarray, recon: np.ndarray, metrics: QualityMetrics) -> dict[str, float]:
    psnr_list, lpips_list, dists_list, msssim_list = [], [], [], []
    for orig, rec in zip(ref, recon, strict=True):
        s = metrics.score(orig, rec)
        psnr_list.append(float(s["psnr"]))
        lpips_list.append(float(s.get("lpips", 0.0)))
        dists_list.append(float(s.get("dists", 0.0)))
        msssim_list.append(float(s.get("ms_ssim", 0.0)))
    return {
        "psnr_db": float(np.mean(psnr_list)),
        "lpips": float(np.mean(lpips_list)),
        "dists": float(np.mean(dists_list)),
        "ms_ssim": float(np.mean(msssim_list)),
    }


def build_vod_ladder(
    video: PreparedVideo,
    output: Path,
    metrics: QualityMetrics,
    *,
    family: str = "hevc",
    segment_frames: int = 32,
) -> list[SegmentManifest]:
    """Encode and cache a VOD segment ladder for ``hevc`` (B1-B3) or ``av1_svc`` (B4)."""
    manifest_path = output / f"{family}_ladder.json"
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
    ladder = HEVC_LADDER_KBPS if family == "hevc" else AV1_SVC_LADDER_KBPS
    segments: list[SegmentManifest] = []
    for seg_idx, start in enumerate(range(0, len(video.frames), segment_frames)):
        chunk = video.frames[start : start + segment_frames]
        reps: list[SegmentRep] = []
        for lvl, kbps in enumerate(ladder):
            if family == "hevc":
                args = [
                    "-c:v", "libx265", "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-b:v", f"{kbps}k", "-maxrate", f"{int(kbps * 1.25)}k",
                    "-bufsize", f"{kbps * 2}k", "-x265-params", "log-level=error",
                ]
                container = "mp4"
            elif family == "av1_svc":
                args = [
                    "-c:v", "libaom-av1", "-cpu-used", "6", "-usage", "realtime",
                    "-pix_fmt", "yuv420p", "-b:v", f"{kbps}k",
                    "-maxrate", f"{int(kbps * 1.25)}k", "-bufsize", f"{kbps * 2}k",
                ]
                container = "mkv"
            else:
                raise ValueError(f"unsupported VOD ladder family: {family}")
            nbytes, recon = _encode_decode_clip(chunk, fps, args, container)
            q = _score_frames(chunk, recon, metrics)
            # Scalar utility aligns with PSNR - perceptual penalty
            utility = q["psnr_db"] / 35.0 - 0.5 * q["lpips"]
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
        "annotation": AV1_SVC_ANNOTATION if family == "av1_svc" else "Local ffmpeg libx265 VOD ladder",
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
