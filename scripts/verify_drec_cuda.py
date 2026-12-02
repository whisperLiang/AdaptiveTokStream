"""Verify DREC CUDA operators (bit-exact vs CPU int64) and real-model smoke tests."""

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

from adaptivetokstream.drec.tables import scale_lut_u8, wsilu_lut_q2_13


def _saturate_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int16)


def _rne_vec(val: np.ndarray, shift: np.ndarray | int) -> np.ndarray:
    v = np.asarray(val, dtype=np.int64)
    s = np.asarray(shift, dtype=np.int64)
    pos = np.maximum(s, 1)
    q = v >> pos
    half = np.int64(1) << (pos - 1)
    rem = v & ((np.int64(1) << pos) - 1)
    round_up = (rem > half) | ((rem == half) & ((q & 1) != 0))
    shifted = q + round_up.astype(np.int64)
    return np.where(s <= 0, v << np.maximum(-s, 0), shifted)


def _cpu_conv1x1(
    x_nhwc: np.ndarray,
    w_hi: np.ndarray,
    w_lo: np.ndarray,
    bias_i64: np.ndarray,
    shift_out: np.ndarray,
    shift_q13: np.ndarray,
    b_out: int,
    epilogue: int,
    wsilu_lut: np.ndarray,
    sc1: np.ndarray | None = None,
    b_sc1: int = 0,
    sc2: np.ndarray | None = None,
    b_sc2: int = 0,
    quant: np.ndarray | None = None,
    b_q_shift: int = 0,
) -> np.ndarray:
    x_i32 = x_nhwc.astype(np.int32)
    x_hi = np.floor_divide(x_i32 + 128, 256)
    x_lo = x_i32 - (x_hi * 256)
    w_hi_i64 = w_hi.astype(np.int64)
    w_lo_i64 = w_lo.astype(np.int64)
    w_full = w_hi_i64 * 256 + w_lo_i64
    x_full = (x_hi * 256 + x_lo).astype(np.int64)
    assert np.array_equal(x_full, x_nhwc.astype(np.int64))
    acc = np.einsum("nhwc,oc->nhwo", x_full, w_full) + bias_i64.reshape(1, 1, 1, -1)

    def _eval_wsilu(a: np.ndarray, sq: np.ndarray, so: np.ndarray) -> np.ndarray:
        u_q13 = _rne_vec(a, sq)
        idx = np.clip(u_q13, -32768, 32767) + 32768
        w_q13 = wsilu_lut[idx].astype(np.int64)
        mid = _rne_vec(w_q13, 13 - b_out) if b_out <= 13 else np.clip(w_q13 << (b_out - 13), -32768, 32767)
        hi = np.clip(_rne_vec(a, so), -32768, 32767)
        return np.where(u_q13 <= -32768, 0, np.where(u_q13 >= 32767, hi, mid))

    if epilogue == 0:
        return _saturate_i16(_rne_vec(acc, shift_out.reshape(1, 1, 1, -1)))
    if epilogue == 1:
        w = _eval_wsilu(acc, shift_q13.reshape(1, 1, 1, -1), shift_out.reshape(1, 1, 1, -1))
        return _saturate_i16(w)
    if epilogue == 2:
        w = _eval_wsilu(acc, shift_q13.reshape(1, 1, 1, -1), shift_out.reshape(1, 1, 1, -1))
        w4 = w.reshape(w.shape[0], w.shape[1], w.shape[2], -1, 4).sum(axis=-1)
        return _saturate_i16(w4)
    if epilogue == 3:
        assert sc1 is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1))
        s1_a = _rne_vec(sc1.astype(np.int64), b_sc1 - b_out)
        return _saturate_i16(base + s1_a)
    if epilogue == 4:
        assert sc1 is not None and sc2 is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1))
        s1_a = _rne_vec(sc1.astype(np.int64), b_sc1 - b_out)
        s2_a = _rne_vec(sc2.astype(np.int64), b_sc2 - b_out)
        return _saturate_i16(base + s1_a + s2_a)
    if epilogue == 5:
        assert quant is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1))
        prod = base * quant.astype(np.int64).reshape(1, 1, 1, -1)
        return _saturate_i16(_rne_vec(prod, b_q_shift))
    if epilogue == 6:
        assert sc1 is not None and quant is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1))
        s1_a = _rne_vec(sc1.astype(np.int64), b_sc1 - b_out)
        prod = (base + s1_a) * quant.astype(np.int64).reshape(1, 1, 1, -1)
        return _saturate_i16(_rne_vec(prod, b_q_shift))
    raise ValueError(f"Unsupported epilogue: {epilogue}")


def _cpu_d3x3(x_nhwc: np.ndarray, w_hwc: np.ndarray, shift: np.ndarray) -> np.ndarray:
    n, h, w, c = x_nhwc.shape
    pad = np.pad(x_nhwc.astype(np.int64), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    acc = np.zeros((n, h, w, c), dtype=np.int64)
    w_i64 = w_hwc.astype(np.int64)
    for kh in range(3):
        for kw in range(3):
            acc += pad[:, kh : kh + h, kw : kw + w, :] * w_i64[kh, kw].reshape(1, 1, 1, c)
    return _saturate_i16(_rne_vec(acc, shift.reshape(1, 1, 1, c)))


def _to_nhwc_cuda(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)
    return t.cuda()


def _from_nhwc_cuda(t: torch.Tensor) -> np.ndarray:
    return t.cpu().permute(0, 2, 3, 1).contiguous().numpy()


def verify_operators() -> dict[str, Any]:
    import inference_extensions_cuda as ext

    lut_w = wsilu_lut_q2_13()
    lut_s = scale_lut_u8(10)
    ext.drec_set_wsilu_lut(torch.from_numpy(lut_w.copy()).cuda())
    ext.drec_set_scale_lut(10, torch.from_numpy(lut_s.copy()).cuda())

    rng = np.random.default_rng(20261201)
    hasher = hashlib.sha256()
    cases = 0

    for epilogue in range(7):
        for sliced in (False, True):
            h, w_dim = (17, 19) if sliced else (32, 40)
            cin = 96 if sliced else 64
            cout = 256 if epilogue == 2 else 64
            c_real_out = cout // 4 if epilogue == 2 else cout
            b_out = 10

            if sliced:
                x_parent = rng.integers(-12000, 12000, size=(1, h, w_dim, cin + 64), dtype=np.int16)
                x_np = x_parent[..., 32 : 32 + cin].copy()
                x_t = _to_nhwc_cuda(x_parent)[:, 32 : 32 + cin, :, :]
            else:
                x_np = rng.integers(-12000, 12000, size=(1, h, w_dim, cin), dtype=np.int16)
                x_t = _to_nhwc_cuda(x_np)

            w_hi_np = rng.integers(-127, 127, size=(cout, cin), dtype=np.int8)
            w_lo_np = rng.integers(0, 256, size=(cout, cin), dtype=np.uint8)
            bias_np = rng.integers(-10_000_000, 10_000_000, size=(cout,), dtype=np.int64)
            shift_out_np = rng.integers(14, 19, size=(cout,), dtype=np.int8)
            shift_q13_np = rng.integers(12, 16, size=(cout,), dtype=np.int8)

            sc1_np = (
                rng.integers(-6000, 6000, size=(1, h, w_dim, c_real_out), dtype=np.int16)
                if epilogue in (3, 4, 6)
                else None
            )
            sc2_np = (
                rng.integers(-6000, 6000, size=(1, h, w_dim, c_real_out), dtype=np.int16)
                if epilogue == 4
                else None
            )
            quant_np = (
                rng.integers(500, 8000, size=(c_real_out,), dtype=np.int16)
                if epilogue in (5, 6)
                else None
            )
            b_sc1 = 9 if sliced else 11
            b_sc2 = 10
            b_q_shift = 12

            sc1_t = _to_nhwc_cuda(sc1_np) if sc1_np is not None else None
            sc2_t = _to_nhwc_cuda(sc2_np) if sc2_np is not None else None
            quant_t = torch.from_numpy(quant_np).cuda() if quant_np is not None else None

            if sliced:
                out_parent = torch.zeros(
                    (1, c_real_out + 64, h, w_dim), dtype=torch.int16, device="cuda"
                ).to(memory_format=torch.channels_last)
                out_t = out_parent[:, 32 : 32 + c_real_out, :, :]
            else:
                out_t = torch.empty(
                    (1, c_real_out, h, w_dim), dtype=torch.int16, device="cuda"
                ).to(memory_format=torch.channels_last)

            ext.drec_conv1x1(
                x_t,
                torch.from_numpy(w_hi_np).cuda(),
                torch.from_numpy(w_lo_np).cuda(),
                torch.from_numpy(bias_np).cuda(),
                torch.from_numpy(shift_out_np).cuda(),
                torch.from_numpy(shift_q13_np).cuda(),
                b_out,
                epilogue,
                sc1_t,
                b_sc1,
                sc2_t,
                b_sc2,
                quant_t,
                b_q_shift,
                out_t,
            )
            torch.cuda.synchronize()
            got = _from_nhwc_cuda(out_t)
            ref = _cpu_conv1x1(
                x_np,
                w_hi_np,
                w_lo_np,
                bias_np,
                shift_out_np,
                shift_q13_np,
                b_out,
                epilogue,
                lut_w,
                sc1=sc1_np,
                b_sc1=b_sc1,
                sc2=sc2_np,
                b_sc2=b_sc2,
                quant=quant_np,
                b_q_shift=b_q_shift,
            )
            mismatches = int(np.count_nonzero(got != ref))
            if mismatches != 0:
                diff = np.abs(got.astype(np.int32) - ref.astype(np.int32))
                raise AssertionError(
                    f"drec_conv1x1 epilogue={epilogue} sliced={sliced}: "
                    f"{mismatches} mismatches, max_diff={int(diff.max())}"
                )
            hasher.update(got.tobytes())
            cases += 1

    # Verify drec_d3x3 (contiguous and channel-sliced)
    for sliced in (False, True):
        h, w_dim, c = (23, 29, 96) if sliced else (32, 40, 128)
        if sliced:
            x_parent = rng.integers(-10000, 10000, size=(1, h, w_dim, c + 64), dtype=np.int16)
            x_np = x_parent[..., 32 : 32 + c].copy()
            x_t = _to_nhwc_cuda(x_parent)[:, 32 : 32 + c, :, :]
            out_parent = torch.zeros(
                (1, c + 64, h, w_dim), dtype=torch.int16, device="cuda"
            ).to(memory_format=torch.channels_last)
            out_t = out_parent[:, 32 : 32 + c, :, :]
        else:
            x_np = rng.integers(-10000, 10000, size=(1, h, w_dim, c), dtype=np.int16)
            x_t = _to_nhwc_cuda(x_np)
            out_t = torch.empty((1, c, h, w_dim), dtype=torch.int16, device="cuda").to(
                memory_format=torch.channels_last
            )
        w_np = rng.integers(-20000, 20000, size=(3, 3, c), dtype=np.int16)
        shift_np = rng.integers(12, 16, size=(c,), dtype=np.int8)
        ext.drec_d3x3(x_t, torch.from_numpy(w_np).cuda(), torch.from_numpy(shift_np).cuda(), out_t)
        torch.cuda.synchronize()
        got = _from_nhwc_cuda(out_t)
        ref = _cpu_d3x3(x_np, w_np, shift_np)
        mismatches = int(np.count_nonzero(got != ref))
        if mismatches != 0:
            raise AssertionError(f"drec_d3x3 sliced={sliced}: {mismatches} mismatches")
        hasher.update(got.tobytes())
        cases += 1

    return {
        "device": torch.cuda.get_device_name(0),
        "cases": cases,
        "mismatches": 0,
        "sha256": hasher.hexdigest(),
    }


def _psnr(ref_u8: np.ndarray, rec_f32: np.ndarray) -> float:
    ref_f = ref_u8.astype(np.float64) / 255.0
    mse = float(np.mean((ref_f - rec_f32.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


def _make_batches(frames_tchw: np.ndarray, unit_frames: int) -> list[Any]:
    from adaptivetokstream.backends.contracts import FrameBatch

    batches = []
    # Unit 0 is always 1 intra frame for predictive codecs
    n = int(frames_tchw.shape[0])
    idx = 0
    while idx < n:
        step = 1 if idx == 0 else min(unit_frames, n - idx)
        ids = tuple(range(idx, idx + step))
        pts = tuple(i * 33_333 for i in ids)
        batches.append(FrameBatch(frames_tchw[idx : idx + step].copy(), ids, pts))
        idx += step
    return batches


def run_smoke(
    prepared: Path,
    official_ckpt: Path,
    a3_ckpt: Path,
    qp: int = 32,
    family: str = "native",
    fixed_qp: bool = False,
    a4_ckpt: Path | None = None,
) -> dict[str, Any]:
    from adaptivetokstream.backends.registry import BackendConfig, build_backend

    raw = np.load(prepared / "frames.npy")
    if raw.ndim == 4 and raw.shape[-1] == 3 and raw.shape[1] != 3:
        frames_tchw = np.ascontiguousarray(raw.transpose(0, 3, 1, 2))
    else:
        frames_tchw = np.ascontiguousarray(raw)
    if frames_tchw.dtype != np.uint8:
        frames_tchw = np.clip(np.round(frames_tchw * 255.0), 0, 255).astype(np.uint8)
    n_frames = int(frames_tchw.shape[0])
    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "frames": n_frames,
        "qp": qp,
        "family": family,
        "fixed_qp": fixed_qp,
    }
    if family == "native":
        cases = [
            ("native_ld_fp16", "native_ld", None, official_ckpt),
            ("native_ld_drec", "native_ld", "drec", official_ckpt),
            ("native_hts_fp16", "native_hts", None, official_ckpt),
            ("native_hts_drec", "native_hts", "drec", official_ckpt),
        ]
    else:
        cases = [
            ("native_ld_a3_drec", "native_ld", "a3-drec", a3_ckpt),
            ("native_hts_a3_drec", "native_hts", "a3-drec", a3_ckpt),
            ("pht_ld_a3_fp16", "pht_ld", "a3", a3_ckpt),
            ("pht_ld_a3_drec", "pht_ld", "a3-drec", a3_ckpt),
            ("pht_hts_a3_fp16", "pht_hts", "a3", a3_ckpt),
            ("pht_hts_a3_drec", "pht_hts", "a3-drec", a3_ckpt),
        ]
        if a4_ckpt is not None and a4_ckpt.is_dir():
            cases.extend([
                ("native_ld_a4_drec", "native_ld", "a4-drec", a4_ckpt),
                ("native_hts_a4_drec", "native_hts", "a4-drec", a4_ckpt),
                ("pht_ld_a4_drec", "pht_ld", "a4-drec", a4_ckpt),
                ("pht_hts_a4_drec", "pht_hts", "a4-drec", a4_ckpt),
            ])
    for name, backend_name, variant, ckpt in cases:
        print(f"--- starting {name} ---", flush=True)
        cfg = BackendConfig(backend=backend_name, variant=variant, checkpoint=ckpt, device="cuda:0")
        codec = build_backend(cfg)
        batches = _make_batches(frames_tchw, codec.capabilities.frames_per_unit)
        qps = [qp] if fixed_qp else [qp, min(63, qp + 16), max(0, qp - 16), 63]

        # Run encoder in isolation from decoder (DCVC g_tensor_pool is process-global)
        enc = codec.create_encoder()
        # Warmup all QPs in valid predictive frame order so CUDA graphs are captured before timing
        for w_idx, w_batch in enumerate(batches[: min(5, len(batches))]):
            w_qp = qps[w_idx % len(qps)] if w_idx > 0 else qp
            enc.encode(w_batch, qp=w_qp)
        enc.reset()
        torch.cuda.synchronize()

        enc_units = []
        enc_refs = []
        t0 = time.perf_counter()
        for idx, batch in enumerate(batches):
            u_qp = qps[idx % len(qps)] if idx > 0 else qp
            u = enc.encode(batch, qp=u_qp)
            enc_units.append(u)
            enc_refs.append(enc.reference_digest())
        torch.cuda.synchronize()
        enc_s = time.perf_counter() - t0
        enc.close()
        del enc
        torch.cuda.empty_cache()

        dec = codec.create_decoder()
        for u in enc_units[: min(5, len(enc_units))]:
            dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage)
            dec.retire(u.descriptor.unit_id)
        dec.reset()
        torch.cuda.synchronize()

        dec_frames_list = []
        dec_refs = []
        t1 = time.perf_counter()
        for u in enc_units:
            out = dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage)
            arr = out.frames.detach().cpu().numpy() if isinstance(out.frames, torch.Tensor) else np.array(out.frames, copy=True)
            dec_frames_list.append(arr.copy())
            dec_refs.append(dec.reference_digest())
            dec.retire(u.descriptor.unit_id)
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t1

        # For native_*, verify determinism via a second pass; for pht_*, encoder and decoder share exact phase.
        if backend_name.startswith("native_"):
            dec.reset()
            dec2_refs = []
            for u in enc_units:
                dec.decode_fragment(u.descriptor, 0, u.payload, u.descriptor.full_stage, render=False)
                dec2_refs.append(dec.reference_digest())
                dec.retire(u.descriptor.unit_id)
            ref_mismatches = sum(1 for a, b in zip(dec_refs, dec2_refs, strict=True) if a != b)
        else:
            ref_mismatches = sum(1 for a, b in zip(enc_refs, dec_refs, strict=True) if a != b)
        rec = np.concatenate(dec_frames_list, axis=0)
        psnr_val = _psnr(frames_tchw[: rec.shape[0]], rec)
        total_bytes = sum(len(u.payload) for u in enc_units)
        bitstream_sha = hashlib.sha256(b"".join(u.payload for u in enc_units)).hexdigest()

        stage_check = "n/a"
        if backend_name.startswith("pht_"):
            dec.reset()
            p_mismatches = 0
            for idx, u in enumerate(enc_units):
                desc = u.descriptor
                last_ref_at_kref: str | None = None
                prev_offset = 0
                for st in range(1, desc.full_stage + 1):
                    end_off = desc.end_offset(st)
                    frag = u.payload[prev_offset:end_off]
                    res = dec.decode_fragment(desc, prev_offset, frag, st, render=(st == desc.full_stage))
                    prev_offset = end_off
                    if st == desc.reference_stage:
                        last_ref_at_kref = dec.reference_digest()
                    elif (
                        st > desc.reference_stage
                        and last_ref_at_kref is not None
                        and dec.reference_digest() != last_ref_at_kref
                    ):
                        p_mismatches += 1
                    assert res.stage == st
                if dec.reference_digest() != enc_refs[idx]:
                    p_mismatches += 1
                dec.retire(desc.unit_id)
            stage_check = f"ok(mismatches={p_mismatches})"
            assert p_mismatches == 0, f"{name}: progressive ref mismatches={p_mismatches}"

        results[name] = {
            "units": len(enc_units),
            "total_bytes": total_bytes,
            "bpp": round(total_bytes * 8.0 / (rec.shape[0] * rec.shape[2] * rec.shape[3]), 6),
            "psnr_db": round(psnr_val, 4),
            "enc_fps": round(rec.shape[0] / enc_s, 2),
            "dec_fps": round(rec.shape[0] / dec_s, 2),
            "ref_mismatches": ref_mismatches,
            "stage_check": stage_check,
            "bitstream_sha256": bitstream_sha[:16],
            "final_ref_sha256": dec_refs[-1][:16] if dec_refs else "",
        }
        print(
            f"[{name}] PSNR={psnr_val:.3f} dB | bytes={total_bytes} | "
            f"enc={results[name]['enc_fps']} FPS | dec={results[name]['dec_fps']} FPS | "
            f"ref_mismatch={ref_mismatches} | {stage_check}",
            flush=True,
        )
        dec.close()
        del dec
        torch.cuda.empty_cache()
        assert ref_mismatches == 0, f"{name}: ref_mismatches={ref_mismatches}"
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepared", type=Path, default=Path("artifacts/data/calibration/car-turn"))
    default_ordered = Path(os.environ.get("ATS_ORDERED_WEIGHTS", "/home/whisperliang/CP-AdapTok/.build/pht-tok/checkpoints"))
    parser.add_argument(
        "--official-ckpt",
        type=Path,
        default=Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", "/home/whisperliang/CP-AdapTok/checkpoints")),
    )
    parser.add_argument(
        "--a3-ckpt",
        type=Path,
        default=Path(os.environ.get("ATS_A3_WEIGHTS", default_ordered / "a3")),
    )
    parser.add_argument(
        "--a4-ckpt",
        type=Path,
        default=Path(os.environ["ATS_A4_WEIGHTS"]) if os.environ.get("ATS_A4_WEIGHTS") else None,
    )
    parser.add_argument("--qp", type=int, default=32)
    parser.add_argument("--family", choices=("native", "ordered"), default="native")
    parser.add_argument("--fixed-qp", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.ops or not args.smoke:
        out["ops"] = verify_operators()
        print("OPS PASS:", json.dumps(out["ops"]), flush=True)
    if args.smoke:
        out["smoke"] = run_smoke(
            args.prepared,
            args.official_ckpt,
            args.a3_ckpt,
            qp=args.qp,
            family=args.family,
            fixed_qp=args.fixed_qp,
            a4_ckpt=args.a4_ckpt,
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
