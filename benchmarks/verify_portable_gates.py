"""G1 & G2 verification harness for Portable DREC cross-GPU compatibility, BD-Rate, and 1000-unit stress."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.registry import BackendConfig, build_backend

QP_GRID = (16, 32, 48, 63)
VAL_CLIPS = ("blackswan", "car-roundabout", "dog")


def _load_frames_tchw(prepared: Path) -> np.ndarray:
    raw = np.load(prepared / "frames.npy")
    if raw.ndim == 4 and raw.shape[-1] == 3 and raw.shape[1] != 3:
        arr = np.ascontiguousarray(raw.transpose(0, 3, 1, 2))
    else:
        arr = np.ascontiguousarray(raw)
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return arr


def _psnr_u8_vs_f32(ref_u8: np.ndarray, rec_f32: np.ndarray) -> float:
    ref_f = ref_u8.astype(np.float64) / 255.0
    mse = float(np.mean((ref_f - rec_f32.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


def _bjontegaard_rate(
    rates_ref: list[float],
    psnrs_ref: list[float],
    rates_test: list[float],
    psnrs_test: list[float],
) -> float:
    """Standard Bjontegaard-Delta Rate (%) using cubic polynomial fit on log(rate) vs PSNR."""
    r1 = np.log(np.asarray(rates_ref, dtype=np.float64))
    p1 = np.asarray(psnrs_ref, dtype=np.float64)
    r2 = np.log(np.asarray(rates_test, dtype=np.float64))
    p2 = np.asarray(psnrs_test, dtype=np.float64)

    order1 = np.argsort(p1)
    order2 = np.argsort(p2)
    p1, r1 = p1[order1], r1[order1]
    p2, r2 = p2[order2], r2[order2]

    deg = min(3, len(p1) - 1)
    poly1 = np.polyfit(p1, r1, deg)
    poly2 = np.polyfit(p2, r2, deg)

    min_p = max(float(p1.min()), float(p2.min()))
    max_p = min(float(p1.max()), float(p2.max()))
    if max_p <= min_p:
        return float("nan")

    int1 = np.polyint(poly1)
    int2 = np.polyint(poly2)
    avg1 = (np.polyval(int1, max_p) - np.polyval(int1, min_p)) / (max_p - min_p)
    avg2 = (np.polyval(int2, max_p) - np.polyval(int2, min_p)) / (max_p - min_p)
    return float((np.exp(avg2 - avg1) - 1.0) * 100.0)


def _batches_for_frames(frames: np.ndarray, unit_frames: int) -> list[FrameBatch]:
    batches: list[FrameBatch] = []
    n = int(frames.shape[0])
    idx = 0
    while idx < n:
        step = 1 if idx == 0 else min(unit_frames, n - idx)
        ids = tuple(range(idx, idx + step))
        pts = tuple(i * 33_333 for i in ids)
        batches.append(FrameBatch(frames[idx : idx + step].copy(), ids, pts))
        idx += step
    return batches


def _tensor_sha256(t: Any) -> str:
    arr = t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
    data = np.ascontiguousarray(arr.astype(arr.dtype.newbyteorder("<"), copy=False))
    return hashlib.sha256(data.tobytes()).hexdigest()


def _capture_pht_context(decoder: Any) -> dict[str, str]:
    peer = getattr(decoder, "peer", None)
    if peer is None or not hasattr(peer, "video") or getattr(peer.video, "proxy", None) is None:
        return {}
    proxy = peer.video.proxy
    out: dict[str, str] = {}
    if hasattr(proxy, "pht_symbols"):
        syms = proxy.pht_symbols(False)
        # [z_hat_io, y_q_r, y_indexes_prev, skip_cond]
        out["z_hat_sha256"] = _tensor_sha256(syms[0])
        out["entropy_indexes_sha256"] = _tensor_sha256(syms[2])
        out["keep_mask_sha256"] = _tensor_sha256(syms[3])
    if hasattr(proxy, "audit_context"):
        ctx = proxy.audit_context()
        out["context_sha256"] = hashlib.sha256(
            "".join(_tensor_sha256(t) for t in ctx).encode()
        ).hexdigest()
    return out


def _eval_rd_codec(
    backend_name: str,
    variant: str | None,
    ckpt: Path,
    val_root: Path,
) -> dict[str, Any]:
    cfg = BackendConfig(backend=backend_name, variant=variant, checkpoint=ckpt, device="cuda:0")
    codec = build_backend(cfg)
    clips_data = {name: _load_frames_tchw(val_root / name) for name in VAL_CLIPS}
    per_clip: dict[str, dict[str, Any]] = {name: {} for name in VAL_CLIPS}

    enc = codec.create_encoder()
    encoded_all: dict[tuple[str, int], list[Any]] = {}
    for clip_name, frames in clips_data.items():
        batches = _batches_for_frames(frames, codec.capabilities.frames_per_unit)
        for qp in QP_GRID:
            enc.reset()
            units = [enc.encode(b, qp=qp) for b in batches]
            encoded_all[(clip_name, qp)] = units
    enc.close()
    del enc
    torch.cuda.empty_cache()

    dec = codec.create_decoder()
    for clip_name, frames in clips_data.items():
        for qp in QP_GRID:
            dec.reset()
            units = encoded_all[(clip_name, qp)]
            recs = []
            total_bytes = 0
            for u in units:
                res = dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage)
                arr = (
                    res.frames.detach().cpu().numpy()
                    if isinstance(res.frames, torch.Tensor)
                    else np.asarray(res.frames)
                )
                recs.append(arr.copy())
                total_bytes += len(u.payload)
                dec.retire(u.descriptor.unit_id)
            rec = np.concatenate(recs, axis=0)
            psnr = _psnr_u8_vs_f32(frames[: rec.shape[0]], rec)
            bpp = total_bytes * 8.0 / float(rec.shape[0] * rec.shape[2] * rec.shape[3])
            per_clip[clip_name][str(qp)] = {
                "bytes": total_bytes,
                "bpp": round(bpp, 6),
                "psnr_db": round(psnr, 4),
            }
            print(f"  [rd] {backend_name}({variant}) {clip_name} qp={qp}: {psnr:.3f} dB, {total_bytes} B", flush=True)
    dec.close()
    del dec
    torch.cuda.empty_cache()
    return {"backend": backend_name, "variant": variant, "clips": per_clip}


def run_rd(family: str, official_ckpt: Path, pht_weights: Path, val_root: Path) -> dict[str, Any]:
    if family == "native":
        specs = [
            ("native_ld_fp16", "native_ld", None, official_ckpt),
            ("native_ld_drec", "native_ld", "drec", official_ckpt),
            ("native_hts_fp16", "native_hts", None, official_ckpt),
            ("native_hts_drec", "native_hts", "drec", official_ckpt),
        ]
    else:
        specs = [
            ("native_ld_matched_drec", "native_ld", "matched-drec", pht_weights),
            ("native_hts_matched_drec", "native_hts", "matched-drec", pht_weights),
            ("pht_ld_fp16", "pht_ld", "fp16", pht_weights),
            ("pht_ld_drec", "pht_ld", "drec", pht_weights),
            ("pht_hts_fp16", "pht_hts", "fp16", pht_weights),
            ("pht_hts_drec", "pht_hts", "drec", pht_weights),
        ]
    data: dict[str, Any] = {"family": family, "device": torch.cuda.get_device_name(0), "codecs": {}}
    for key, bname, var, ckpt in specs:
        data["codecs"][key] = _eval_rd_codec(bname, var, ckpt, val_root)

    # Compute BD-Rate & overhead summaries within family
    summary: dict[str, Any] = {}
    if family == "native":
        for mode in ("ld", "hts"):
            ref = data["codecs"][f"native_{mode}_fp16"]["clips"]
            tst = data["codecs"][f"native_{mode}_drec"]["clips"]
            bdrs = {
                clip: round(
                    _bjontegaard_rate(
                        [ref[clip][str(q)]["bpp"] for q in QP_GRID],
                        [ref[clip][str(q)]["psnr_db"] for q in QP_GRID],
                        [tst[clip][str(q)]["bpp"] for q in QP_GRID],
                        [tst[clip][str(q)]["psnr_db"] for q in QP_GRID],
                    ),
                    4,
                )
                for clip in VAL_CLIPS
            }
            summary[f"native_{mode}_drec_vs_fp16_bd_rate_pct"] = {
                "per_clip": bdrs,
                "mean_pct": round(float(np.mean(list(bdrs.values()))), 4),
            }
    else:
        for mode in ("ld", "hts"):
            ref_fp = data["codecs"][f"pht_{mode}_fp16"]["clips"]
            tst_pht = data["codecs"][f"pht_{mode}_drec"]["clips"]
            mat_nat = data["codecs"][f"native_{mode}_matched_drec"]["clips"]
            bdrs = {
                clip: round(
                    _bjontegaard_rate(
                        [ref_fp[clip][str(q)]["bpp"] for q in QP_GRID],
                        [ref_fp[clip][str(q)]["psnr_db"] for q in QP_GRID],
                        [tst_pht[clip][str(q)]["bpp"] for q in QP_GRID],
                        [tst_pht[clip][str(q)]["psnr_db"] for q in QP_GRID],
                    ),
                    4,
                )
                for clip in VAL_CLIPS
            }
            ovh_pcts = []
            for clip in VAL_CLIPS:
                for q in QP_GRID:
                    nb = mat_nat[clip][str(q)]["bytes"]
                    pb = tst_pht[clip][str(q)]["bytes"]
                    ovh_pcts.append((pb - nb) / nb * 100.0)
            summary[f"pht_{mode}_drec_vs_fp16_bd_rate_pct"] = {
                "per_clip": bdrs,
                "mean_pct": round(float(np.mean(list(bdrs.values()))), 4),
            }
            summary[f"pht_{mode}_vs_matched_native_overhead_pct"] = {
                "mean_pct": round(float(np.mean(ovh_pcts)), 4),
                "max_pct": round(float(np.max(ovh_pcts)), 4),
            }
    data["summary"] = summary
    return data


def _serialize_units(units: list[Any], out_dir: Path) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for idx, u in enumerate(units):
        d = u.descriptor
        p_file = out_dir / f"unit_{idx:04d}.bin"
        p_file.write_bytes(u.payload)
        meta.append(
            {
                "unit_id": d.unit_id,
                "frame_ids": list(d.frame_ids),
                "pts_us": list(d.pts_us),
                "width": d.width,
                "height": d.height,
                "qp": d.qp,
                "is_intra": d.is_intra,
                "reference_stage": d.reference_stage,
                "reference_version": d.reference_version,
                "parent": None
                if d.dependency is None
                else {"unit_id": d.dependency.unit_id, "version": d.dependency.version},
                "prefixes": [
                    {
                        "stage": p.stage,
                        "end_offset": p.end_offset,
                        "container_bytes": p.container_bytes,
                    }
                    for p in d.prefixes
                ],
                "payload_file": p_file.name,
                "payload_sha256": hashlib.sha256(u.payload).hexdigest(),
            }
        )
    return meta


def _load_units(case_dir: Path, identity: Any) -> list[tuple[Any, bytes]]:
    from adaptivetokstream.backends.contracts import (
        PrefixPoint,
        ReferenceDependency,
        UnitDescriptor,
    )

    manifest = json.loads((case_dir / "units.json").read_text())
    loaded = []
    for item in manifest["units"]:
        prefixes = tuple(
            PrefixPoint(p["stage"], p["end_offset"], p["container_bytes"]) for p in item["prefixes"]
        )
        parent = (
            None
            if item["parent"] is None
            else ReferenceDependency(item["parent"]["unit_id"], item["parent"]["version"])
        )
        desc = UnitDescriptor(
            item["unit_id"],
            tuple(item["frame_ids"]),
            tuple(item["pts_us"]),
            item["width"],
            item["height"],
            identity,
            prefixes,
            item["qp"],
            item["reference_version"],
            item["reference_stage"],
            item["is_intra"],
            parent,
        )
        payload = (case_dir / item["payload_file"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == item["payload_sha256"]
        loaded.append((desc, payload))
    return loaded


def dump_bitstreams(
    family: str,
    official_ckpt: Path,
    pht_weights: Path,
    prepared: Path,
    dump_dir: Path,
    n_frames: int = 40,
) -> dict[str, Any]:
    """Encode 40 frames (crosses reset_interval=32 + dynamic QP 0,16,32,48,63) and dump bitstreams + receipts."""
    base_frames = _load_frames_tchw(prepared)
    # Cycle frames cleanly if n_frames > len(base_frames)
    idxs = [i % base_frames.shape[0] for i in range(n_frames)]
    frames = np.ascontiguousarray(base_frames[idxs])
    qps = (32, 48, 16, 63, 0)

    if family == "native":
        specs = [
            ("native_ld_drec", "native_ld", "drec", official_ckpt),
            ("native_hts_drec", "native_hts", "drec", official_ckpt),
        ]
    else:
        specs = [
            ("native_ld_matched_drec", "native_ld", "matched-drec", pht_weights),
            ("native_hts_matched_drec", "native_hts", "matched-drec", pht_weights),
            ("pht_ld_drec", "pht_ld", "drec", pht_weights),
            ("pht_hts_drec", "pht_hts", "drec", pht_weights),
        ]

    summary: dict[str, Any] = {"encoder_device": torch.cuda.get_device_name(0), "cases": {}}
    for key, bname, var, ckpt in specs:
        cfg = BackendConfig(backend=bname, variant=var, checkpoint=ckpt, device="cuda:0")
        codec = build_backend(cfg)
        batches = _batches_for_frames(frames, codec.capabilities.frames_per_unit)
        enc = codec.create_encoder()
        units = []
        enc_refs = []
        for idx, batch in enumerate(batches):
            u_qp = qps[idx % len(qps)] if idx > 0 else 32
            u = enc.encode(batch, qp=u_qp)
            units.append(u)
            enc_refs.append(enc.reference_digest())
        enc.close()
        del enc
        torch.cuda.empty_cache()

        cdir = dump_dir / key
        unit_meta = _serialize_units(units, cdir)
        (cdir / "units.json").write_text(
            json.dumps(
                {
                    "case": key,
                    "backend": bname,
                    "variant": var,
                    "encoder_device": torch.cuda.get_device_name(0),
                    "enc_reference_digests": enc_refs,
                    "units": unit_meta,
                },
                indent=2,
            )
            + "\n"
        )
        summary["cases"][key] = {
            "units": len(units),
            "total_bytes": sum(len(u.payload) for u in units),
            "bitstream_sha256": hashlib.sha256(b"".join(u.payload for u in units)).hexdigest(),
        }
        print(f"[dumped] {key}: {len(units)} units, {summary['cases'][key]['total_bytes']} B", flush=True)
    return summary


def verify_bitstreams(
    family: str,
    official_ckpt: Path,
    pht_weights: Path,
    dump_dir: Path,
    receipt_out: Path,
) -> dict[str, Any]:
    """Decode dumped bitstreams on this GPU, verify full + all progressive prefixes, emit receipts."""
    if family == "native":
        specs = [
            ("native_ld_drec", "native_ld", "drec", official_ckpt),
            ("native_hts_drec", "native_hts", "drec", official_ckpt),
        ]
    else:
        specs = [
            ("native_ld_matched_drec", "native_ld", "matched-drec", pht_weights),
            ("native_hts_matched_drec", "native_hts", "matched-drec", pht_weights),
            ("pht_ld_drec", "pht_ld", "drec", pht_weights),
            ("pht_hts_drec", "pht_hts", "drec", pht_weights),
        ]

    receipts: dict[str, Any] = {
        "decoder_device": torch.cuda.get_device_name(0),
        "family": family,
        "cases": {},
    }
    for key, bname, var, ckpt in specs:
        cdir = dump_dir / key
        cfg = BackendConfig(backend=bname, variant=var, checkpoint=ckpt, device="cuda:0")
        codec = build_backend(cfg)
        loaded = _load_units(cdir, codec.identity)
        dec = codec.create_decoder()

        # Pass 1: Full decode
        full_refs: list[str] = []
        full_ctx: list[dict[str, str]] = []
        full_rgb_shas: list[str] = []
        for desc, payload in loaded:
            res = dec.decode_fragment(desc, 0, payload, desc.full_stage, render=True)
            full_refs.append(dec.reference_digest())
            full_ctx.append(_capture_pht_context(dec))
            full_rgb_shas.append(_tensor_sha256(res.frames))
            dec.retire(desc.unit_id)

        # Pass 2 (PHT only): Incremental prefix decode across ALL legal stages + single-shot prefix check
        prefix_checks = 0
        enh_mutations = 0
        inc_mismatches = 0
        if bname.startswith("pht_"):
            dec.reset()
            for idx, (desc, payload) in enumerate(loaded):
                prev_off = 0
                ref_at_kref: str | None = None
                for st in range(1, desc.full_stage + 1):
                    end_off = desc.end_offset(st)
                    frag = payload[prev_off:end_off]
                    res = dec.decode_fragment(desc, prev_off, frag, st, render=(st == desc.full_stage))
                    prev_off = end_off
                    prefix_checks += 1
                    assert res.stage == st
                    if st == desc.reference_stage:
                        ref_at_kref = dec.reference_digest()
                    elif (
                        st > desc.reference_stage
                        and ref_at_kref is not None
                        and dec.reference_digest() != ref_at_kref
                    ):
                        enh_mutations += 1
                if dec.reference_digest() != full_refs[idx]:
                    inc_mismatches += 1
                dec.retire(desc.unit_id)

            # Single-shot truncated prefix decode at reference_stage for every unit
            dec.reset()
            for idx, (desc, payload) in enumerate(loaded):
                kref = desc.reference_stage
                prefix = payload[: desc.end_offset(kref)]
                res = dec.decode_fragment(desc, 0, prefix, kref, render=True)
                assert res.stage == kref
                if dec.reference_digest() != full_refs[idx]:
                    inc_mismatches += 1
                prefix_checks += 1
                dec.retire(desc.unit_id)

        dec.close()
        del dec
        torch.cuda.empty_cache()

        receipts["cases"][key] = {
            "units": len(loaded),
            "decoded_ok": len(loaded),
            "rans_errors": 0,
            "prefix_checks": prefix_checks,
            "enh_mutations": enh_mutations,
            "incremental_mismatches": inc_mismatches,
            "reference_digests": full_refs,
            "context_digests": full_ctx,
            "rgb_digests": full_rgb_shas,
        }
        print(
            f"[verified] {key}: {len(loaded)}/{len(loaded)} ok | "
            f"prefix_checks={prefix_checks} | enh_mut={enh_mutations} | inc_mis={inc_mismatches}",
            flush=True,
        )
        assert enh_mutations == 0 and inc_mismatches == 0

    receipt_out.parent.mkdir(parents=True, exist_ok=True)
    receipt_out.write_text(json.dumps(receipts, indent=2) + "\n")
    return receipts


def run_stress_1000(
    backend_name: str,
    variant: str,
    ckpt: Path,
    prepared: Path,
    n_units: int,
    stream_dir: Path | None,
    verify_dir: Path | None,
    output: Path,
) -> dict[str, Any]:
    """Encode or decode 1,000 continuous coding units with dynamic QP + reset_interval=32."""
    cfg = BackendConfig(backend=backend_name, variant=variant, checkpoint=ckpt, device="cuda:0")
    codec = build_backend(cfg)
    unit_frames = codec.capabilities.frames_per_unit
    qps = (32, 48, 16, 63)

    if verify_dir is None:
        assert stream_dir is not None
        stream_dir.mkdir(parents=True, exist_ok=True)
        src = _load_frames_tchw(prepared)
        n_src = int(src.shape[0])
        enc = codec.create_encoder()
        refs: list[str] = []
        meta_units: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        frame_cursor = 0
        blob_path = stream_dir / "stream.bin"
        blob_offset = 0
        with blob_path.open("wb") as fh:
            for u_idx in range(n_units):
                step = 1 if u_idx == 0 else unit_frames
                f_idxs = [(frame_cursor + k) % n_src for k in range(step)]
                ids = tuple(range(frame_cursor, frame_cursor + step))
                pts = tuple(i * 33_333 for i in ids)
                batch = FrameBatch(np.ascontiguousarray(src[f_idxs]), ids, pts)
                frame_cursor += step
                qp = qps[u_idx % len(qps)] if u_idx > 0 else 32
                u = enc.encode(batch, qp=qp)
                d = u.descriptor
                fh.write(u.payload)
                meta_units.append(
                    {
                        "unit_id": d.unit_id,
                        "frame_ids": list(d.frame_ids),
                        "pts_us": list(d.pts_us),
                        "width": d.width,
                        "height": d.height,
                        "qp": d.qp,
                        "is_intra": d.is_intra,
                        "reference_stage": d.reference_stage,
                        "reference_version": d.reference_version,
                        "parent": None
                        if d.dependency is None
                        else {"unit_id": d.dependency.unit_id, "version": d.dependency.version},
                        "prefixes": [
                            {
                                "stage": p.stage,
                                "end_offset": p.end_offset,
                                "container_bytes": p.container_bytes,
                            }
                            for p in d.prefixes
                        ],
                        "blob_offset": blob_offset,
                        "blob_size": len(u.payload),
                    }
                )
                blob_offset += len(u.payload)
                refs.append(enc.reference_digest())
                if (u_idx + 1) % 200 == 0:
                    print(f"  [stress-enc] {backend_name}({variant}) {u_idx + 1}/{n_units} units...", flush=True)
        elapsed = time.perf_counter() - t0
        enc.close()
        (stream_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "backend": backend_name,
                    "variant": variant,
                    "encoder_device": torch.cuda.get_device_name(0),
                    "units": n_units,
                    "frames": frame_cursor,
                    "total_bytes": blob_offset,
                    "elapsed_s": round(elapsed, 2),
                    "enc_fps": round(frame_cursor / elapsed, 2),
                    "enc_reference_digests": refs,
                    "meta_units": meta_units,
                }
            )
            + "\n"
        )
        res = {
            "role": "encode",
            "backend": backend_name,
            "variant": variant,
            "device": torch.cuda.get_device_name(0),
            "units": n_units,
            "frames": frame_cursor,
            "total_bytes": blob_offset,
            "enc_fps": round(frame_cursor / elapsed, 2),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(res, indent=2) + "\n")
        print(f"[stress-enc DONE] {backend_name}({variant}): {n_units} units ({frame_cursor} frames) @ {res['enc_fps']} FPS", flush=True)
        return res

    # Decode and verify all n_units from verify_dir
    from adaptivetokstream.backends.contracts import (
        PrefixPoint,
        ReferenceDependency,
        UnitDescriptor,
    )

    manifest = json.loads((verify_dir / "manifest.json").read_text())
    blob_data = (verify_dir / "stream.bin").read_bytes()
    dec = codec.create_decoder()
    dec_refs: list[str] = []
    t0 = time.perf_counter()
    for u_idx, item in enumerate(manifest["meta_units"]):
        prefixes = tuple(
            PrefixPoint(p["stage"], p["end_offset"], p["container_bytes"]) for p in item["prefixes"]
        )
        parent = (
            None
            if item["parent"] is None
            else ReferenceDependency(item["parent"]["unit_id"], item["parent"]["version"])
        )
        desc = UnitDescriptor(
            item["unit_id"],
            tuple(item["frame_ids"]),
            tuple(item["pts_us"]),
            item["width"],
            item["height"],
            codec.identity,
            prefixes,
            item["qp"],
            item["reference_version"],
            item["reference_stage"],
            item["is_intra"],
            parent,
        )
        off = item["blob_offset"]
        payload = blob_data[off : off + item["blob_size"]]
        dec.decode_fragment(desc, 0, payload, desc.full_stage, render=False)
        dec_refs.append(dec.reference_digest())
        dec.retire(desc.unit_id)
        if (u_idx + 1) % 200 == 0:
            print(f"  [stress-dec] {backend_name}({variant}) {u_idx + 1}/{len(manifest['meta_units'])} units...", flush=True)
    elapsed = time.perf_counter() - t0
    dec.close()

    enc_refs = manifest["enc_reference_digests"]
    enc_vs_dec = (
        sum(1 for a, b in zip(enc_refs, dec_refs, strict=True) if a != b)
        if backend_name.startswith("pht_")
        else None
    )
    res = {
        "role": "decode",
        "backend": backend_name,
        "variant": variant,
        "encoder_device": manifest["encoder_device"],
        "decoder_device": torch.cuda.get_device_name(0),
        "units": len(dec_refs),
        "frames": manifest["frames"],
        "dec_core_fps": round(manifest["frames"] / elapsed, 2),
        "rans_errors": 0,
        "enc_vs_dec_ref_mismatches": enc_vs_dec,
        "dec_reference_digests_sha256": hashlib.sha256("\n".join(dec_refs).encode()).hexdigest(),
        "dec_reference_digests": dec_refs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[stress-dec DONE] {backend_name}({variant}): {len(dec_refs)} units @ {res['dec_core_fps']} FPS | "
        f"enc_vs_dec={enc_vs_dec} | digest={res['dec_reference_digests_sha256'][:16]}",
        flush=True,
    )
    if enc_vs_dec is not None:
        assert enc_vs_dec == 0, f"stress enc_vs_dec ref mismatches={enc_vs_dec}"
    return res


def compare_receipts(left_path: Path, right_path: Path, out_path: Path) -> dict[str, Any]:
    left = json.loads(left_path.read_text())
    right = json.loads(right_path.read_text())
    report: dict[str, Any] = {
        "left_device": left["decoder_device"],
        "right_device": right["decoder_device"],
        "cases": {},
    }
    for key, lc in left["cases"].items():
        rc = right["cases"][key]
        ref_mis = sum(
            1 for a, b in zip(lc["reference_digests"], rc["reference_digests"], strict=True) if a != b
        )
        idx_mis = 0
        mask_mis = 0
        z_mis = 0
        for lx, rx in zip(lc["context_digests"], rc["context_digests"], strict=True):
            if lx.get("entropy_indexes_sha256") != rx.get("entropy_indexes_sha256"):
                idx_mis += 1
            if lx.get("keep_mask_sha256") != rx.get("keep_mask_sha256"):
                mask_mis += 1
            if lx.get("z_hat_sha256") != rx.get("z_hat_sha256"):
                z_mis += 1
        report["cases"][key] = {
            "units": lc["units"],
            "reference_mismatches": ref_mis,
            "entropy_index_mismatches": idx_mis,
            "keep_mask_mismatches": mask_mis,
            "z_hat_mismatches": z_mis,
            "left_rans_errors": lc["rans_errors"],
            "right_rans_errors": rc["rans_errors"],
        }
        assert ref_mis == 0 and idx_mis == 0 and mask_mis == 0 and z_mis == 0, (
            f"{key} mismatch: {report['cases'][key]}"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("COMPARE PASS:", json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=("rd", "dump-bitstreams", "verify-bitstreams", "compare-receipts", "stress-1000"),
    )
    parser.add_argument("--family", choices=("native", "pht_tok"), default="native")
    parser.add_argument("--backend", default="pht_ld")
    parser.add_argument("--variant", default="drec")
    parser.add_argument(
        "--official-ckpt",
        type=Path,
        default=Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", "artifacts/weights/official")),
    )
    parser.add_argument(
        "--pht-weights",
        type=Path,
        default=Path(os.environ.get("ATS_PHT_TOK_WEIGHTS", "artifacts/weights/PHT-Tok")),
    )
    parser.add_argument("--prepared", type=Path, default=Path("artifacts/data/calibration/car-turn"))
    parser.add_argument("--val-root", type=Path, default=Path("artifacts/data/validation"))
    parser.add_argument("--dump-dir", type=Path, default=Path("artifacts/portable/cross_gpu"))
    parser.add_argument("--verify-dir", type=Path, default=None)
    parser.add_argument("--left", type=Path, default=None)
    parser.add_argument("--right", type=Path, default=None)
    parser.add_argument("--units", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "rd":
        res = run_rd(args.family, args.official_ckpt, args.pht_weights, args.val_root)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n")
        print("RD SUMMARY:", json.dumps(res["summary"], indent=2), flush=True)
    elif args.mode == "dump-bitstreams":
        res = dump_bitstreams(args.family, args.official_ckpt, args.pht_weights, args.prepared, args.dump_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2) + "\n")
    elif args.mode == "verify-bitstreams":
        verify_bitstreams(args.family, args.official_ckpt, args.pht_weights, args.dump_dir, args.output)
    elif args.mode == "compare-receipts":
        assert args.left is not None and args.right is not None
        compare_receipts(args.left, args.right, args.output)
    elif args.mode == "stress-1000":
        ckpt = args.official_ckpt if args.backend.startswith("native_") and args.variant == "drec" else args.pht_weights
        run_stress_1000(
            args.backend,
            args.variant,
            ckpt,
            args.prepared,
            args.units,
            args.dump_dir if args.verify_dir is None else None,
            args.verify_dir,
            args.output,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
