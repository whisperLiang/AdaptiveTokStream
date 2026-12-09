"""Authentic HM-SHM SHVC multi-layer scalable encoder/decoder wrapper for Grad (B4).

Uses the compiled HM-SHM reference binaries in ``artifacts/bin/shvc/`` (built via
``scripts/build_shvc.sh``; falls back to ``third_party/swift/baselines/shvc/bin/``)
(``TAppEncoderStatic`` / ``TAppDecoderStatic``) to produce true inter-layer predicted
SNR-scalable SHVC bitstreams, splits Annex-B NAL units by ``nuh_layer_id`` to measure
exact cumulative layer byte sizes, and decodes each layer subset via ``TAppDecoderStatic``
to verify real layered decodability and compute exact reconstruction quality.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from adaptivetokstream.media import PreparedVideo, write_json
from adaptivetokstream.metrics import QualityMetrics
from benchmarks.baselines.abr import SegmentManifest, SegmentRep

SHVC_ROOT = Path("third_party/swift/baselines/shvc")
SHVC_ARTIFACT_BIN = Path("artifacts/bin/shvc")


def _resolve_shvc_bin(name: str) -> Path:
    artifact_bin = SHVC_ARTIFACT_BIN / name
    if artifact_bin.is_file():
        return artifact_bin
    return SHVC_ROOT / "bin" / name


SHVC_ENC = _resolve_shvc_bin("TAppEncoderStatic")
SHVC_DEC = _resolve_shvc_bin("TAppDecoderStatic")
SHVC_BASE_CFG = SHVC_ROOT / "cfg/encoder_lowdelay_P_main.cfg"
SHVC_DEFAULT_QPS = (38, 32, 26)


def _parse_annexb_nals(bitstream: bytes) -> list[tuple[int, bytes]]:
    """Parse Annex-B SHVC bitstream into ordered ``(nuh_layer_id, nal_bytes)`` tuples."""
    i = 0
    n = len(bitstream)
    starts: list[int] = []
    while i < n - 3:
        if bitstream[i : i + 4] == b"\x00\x00\x00\x01":
            starts.append(i)
            i += 4
        elif bitstream[i : i + 3] == b"\x00\x00\x01":
            starts.append(i)
            i += 3
        else:
            i += 1
    out: list[tuple[int, bytes]] = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else n
        nal = bitstream[s:e]
        hdr_off = 4 if nal.startswith(b"\x00\x00\x00\x01") else 3
        if len(nal) < hdr_off + 2:
            continue
        b0, b1 = nal[hdr_off], nal[hdr_off + 1]
        layer_id = ((b0 & 0x01) << 5) | ((b1 >> 3) & 0x1F)
        out.append((layer_id, nal))
    return out


def _rgb_to_yuv420(frames_chw: np.ndarray, yuv_path: Path, fps: float) -> None:
    t, _, h, w = frames_chw.shape
    hwc = np.ascontiguousarray(frames_chw.transpose(0, 2, 3, 1))
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "pipe:0",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", str(yuv_path),
    ]
    subprocess.run(cmd, input=hwc.tobytes(), check=True)


def _yuv420_to_rgb(yuv_path: Path, frames: int, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", f"{width}x{height}", "-i", str(yuv_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    hwc = np.frombuffer(raw, dtype=np.uint8).reshape(frames, height, width, 3)
    return np.ascontiguousarray(hwc.transpose(0, 3, 1, 2))


def _write_shvc_layers_cfg(path: Path, qps: tuple[int, ...]) -> None:
    nl = len(qps)
    lines = [
        f"NumLayers                     : {nl}",
        "NonHEVCBase                   : 0",
        "ScalabilityMask1              : 0",
        "ScalabilityMask2              : 1",
        "ScalabilityMask3              : 0",
        "AdaptiveResolutionChange      : 0",
        "SkipPictureAtArcSwitch        : 0",
        "MaxTidRefPresentFlag          : 1",
        "CrossLayerPictureTypeAlignFlag: 1",
        "CrossLayerIrapAlignFlag       : 1",
        "SEIpictureDigest              : 0",
        "",
        f"QP0                           : {qps[0]}",
        "MaxTidIlRefPicsPlus10         : 1",
        "RateControl0                  : 0",
        "WaveFrontSynchro0             : 0",
        "",
    ]
    for lyr in range(1, nl):
        lines += [
            f"QP{lyr}                           : {qps[lyr]}",
            f"NumSamplePredRefLayers{lyr}       : 1",
            f"SamplePredRefLayerIds{lyr}        : {lyr - 1}",
            f"NumMotionPredRefLayers{lyr}       : 1",
            f"MotionPredRefLayerIds{lyr}        : {lyr - 1}",
            f"NumActiveRefLayers{lyr}           : 1",
            f"PredLayerIds{lyr}                 : 0",
            f"RateControl{lyr}                  : 0",
            f"WaveFrontSynchro{lyr}             : 0",
            "",
        ]
    lines.append(f"NumLayerSets                  : {nl}")
    for lyr in range(1, nl):
        ids = " ".join(str(x) for x in range(lyr + 1))
        lines.append(f"NumLayerInIdList{lyr}             : {lyr + 1}")
        lines.append(f"LayerSetLayerIdList{lyr}          : {ids}")
    lines += [
        "NumAddLayerSets               : 0",
        f"NumOutputLayerSets            : {nl}",
        "DefaultTargetOutputLayerIdc   : 1",
        f"NumLayersInOutputLayerSet     : {' '.join('1' for _ in range(nl - 1))}",
    ]
    for lyr in range(1, nl):
        lines.append(f"ListOfOutputLayers{lyr}           : {lyr}")
    path.write_text("\n".join(lines) + "\n")


def encode_shvc_clip(
    frames_chw: np.ndarray,
    fps: float,
    qps: tuple[int, ...] = SHVC_DEFAULT_QPS,
) -> list[tuple[int, np.ndarray]]:
    """Encode a clip into a true multi-layer SHVC bitstream and decode each cumulative layer."""
    shvc_enc = _resolve_shvc_bin("TAppEncoderStatic")
    shvc_dec = _resolve_shvc_bin("TAppDecoderStatic")
    if not shvc_enc.is_file() or not shvc_dec.is_file():
        raise FileNotFoundError(
            f"SHVC binaries not found at {SHVC_ARTIFACT_BIN} or {SHVC_ROOT / 'bin'}. "
            "Run `bash scripts/build_shvc.sh` first."
        )
    t, _, h, w = frames_chw.shape
    with tempfile.TemporaryDirectory(prefix="ats-shvc-") as tmp_str:
        tmp = Path(tmp_str)
        in_yuv = tmp / "in.yuv"
        _rgb_to_yuv420(frames_chw, in_yuv, fps)
        layers_cfg = tmp / "layers.cfg"
        _write_shvc_layers_cfg(layers_cfg, qps)
        bitstream_path = tmp / "stream.bin"

        enc_cmd = [
            str(shvc_enc),
            "-c", str(SHVC_BASE_CFG),
            "-c", str(layers_cfg),
            f"--FramesToBeEncoded={t}",
            f"--BitstreamFile={bitstream_path}",
        ]
        for lyr in range(len(qps)):
            enc_cmd += [
                f"--InputFile{lyr}={in_yuv}",
                f"--FrameRate{lyr}={int(round(fps))}",
                f"--SourceWidth{lyr}={w}",
                f"--SourceHeight{lyr}={h}",
                f"--ReconFile{lyr}={tmp / f'enc_rec_{lyr}.yuv'}",
            ]
        subprocess.run(enc_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        raw_bits = bitstream_path.read_bytes()
        ordered_nals = _parse_annexb_nals(raw_bits)

        results: list[tuple[int, np.ndarray]] = []
        for target_lyr in range(len(qps)):
            # Cumulative authentic sub-bitstream preserving access-unit order for layers 0..target_lyr
            sub_bits = b"".join(nal for lid, nal in ordered_nals if lid <= target_lyr)
            sub_path = tmp / f"sub_l{target_lyr}.bin"
            sub_path.write_bytes(sub_bits)
            dec_out = tmp / f"dec_l{target_lyr}.yuv"
            dec_cmd = [
                str(shvc_dec),
                "-b", str(sub_path),
                f"-o{target_lyr}", str(dec_out),
                "-ls", str(target_lyr + 1),
                "-olsidx", str(target_lyr),
            ]
            subprocess.run(dec_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            recon = _yuv420_to_rgb(dec_out, t, w, h)
            results.append((len(sub_bits), recon))
        return results


def build_shvc_vod_ladder(
    video: PreparedVideo,
    output: Path,
    metrics: QualityMetrics,
    *,
    qps: tuple[int, ...] = SHVC_DEFAULT_QPS,
    segment_frames: int = 32,
    gop_frames: int | None = None,
    workers: int = 1,
) -> list[SegmentManifest]:
    """Encode and cache an authentic HM-SHM SHVC multi-layer VOD ladder for Grad (B4)."""
    tag = "_".join(str(q) for q in qps)
    if gop_frames is not None:
        if segment_frames % gop_frames != 0:
            raise ValueError(f"gop_frames={gop_frames} must divide segment_frames={segment_frames}")
        manifest_path = output / f"shvc_qps{tag}_gop{gop_frames}_seg{segment_frames}_ladder.json"
    else:
        manifest_path = output / f"shvc_qps{tag}_seg{segment_frames}_ladder.json"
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
    segments: list[SegmentManifest] = []
    if gop_frames is not None:
        gop_starts = list(range(0, len(video.frames), gop_frames))
        gop_chunks = [video.frames[s : s + gop_frames] for s in gop_starts]
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            decoded_gops = list(pool.map(lambda ch: encode_shvc_clip(ch, fps, qps=qps), gop_chunks))
        gop_stats: list[list[tuple[int, int, float, float, float, float]]] = []
        for chunk, decoded_layers in zip(gop_chunks, decoded_gops):
            n_ch = len(chunk)
            per_lvl: list[tuple[int, int, float, float, float, float]] = []
            for cum_bytes, recon in decoded_layers:
                rows = metrics.frames(chunk, recon)
                per_lvl.append((
                    cum_bytes,
                    n_ch,
                    float(np.mean([r["psnr"] for r in rows])),
                    float(np.mean([r.get("lpips", 0.0) for r in rows])),
                    float(np.mean([r.get("dists", 0.0) for r in rows])),
                    float(np.mean([r.get("ms_ssim", 0.0) for r in rows])),
                ))
            gop_stats.append(per_lvl)

        gops_per_seg = segment_frames // gop_frames
        for seg_idx, g0 in enumerate(range(0, len(gop_stats), gops_per_seg)):
            seg_gops = gop_stats[g0 : g0 + gops_per_seg]
            total_f = sum(g[0][1] for g in seg_gops)
            reps: list[SegmentRep] = []
            for lvl in range(len(qps)):
                tot_bytes = sum(g[lvl][0] for g in seg_gops)
                psnr = sum(g[lvl][2] * g[lvl][1] for g in seg_gops) / total_f
                lpips = sum(g[lvl][3] * g[lvl][1] for g in seg_gops) / total_f
                dists = sum(g[lvl][4] * g[lvl][1] for g in seg_gops) / total_f
                msssim = sum(g[lvl][5] * g[lvl][1] for g in seg_gops) / total_f
                reps.append(SegmentRep(
                    level=lvl, bytes=tot_bytes, psnr_db=psnr,
                    lpips=lpips, dists=dists, ms_ssim=msssim, utility=psnr,
                ))
            segments.append(SegmentManifest(
                index=seg_idx, duration_s=total_f / fps, frames=total_f, reps=tuple(reps),
            ))
    else:
        for seg_idx, start in enumerate(range(0, len(video.frames), segment_frames)):
            chunk = video.frames[start : start + segment_frames]
            decoded_layers = encode_shvc_clip(chunk, fps, qps=qps)
            reps = []
            for lvl, (cum_bytes, recon) in enumerate(decoded_layers):
                rows = metrics.frames(chunk, recon)
                psnr = float(np.mean([r["psnr"] for r in rows]))
                lpips = float(np.mean([r.get("lpips", 0.0) for r in rows]))
                dists = float(np.mean([r.get("dists", 0.0) for r in rows]))
                msssim = float(np.mean([r.get("ms_ssim", 0.0) for r in rows]))
                reps.append(SegmentRep(
                    level=lvl, bytes=cum_bytes, psnr_db=psnr,
                    lpips=lpips, dists=dists, ms_ssim=msssim, utility=psnr,
                ))
            segments.append(SegmentManifest(
                index=seg_idx, duration_s=len(chunk) / fps, frames=len(chunk), reps=tuple(reps),
            ))

    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {
        "family": "shvc_authentic",
        "qps": list(qps),
        "segment_frames": segment_frames,
        "annotation": "Authentic HM-SHM SHVC SNR-scalable bitstream with true inter-layer prediction",
        "segments": [
            {
                "index": s.index, "duration_s": s.duration_s, "frames": s.frames,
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
    })
    return segments
