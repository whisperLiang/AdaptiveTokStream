"""Train-only DREC activation range calibration and canonical table generator.

Reads ONLY prepared Train/calibration clips (never Validation or Test), performs
zero gradient/weight updates, records max(|x|) across all DREC tensor boundaries
for QP in {0, 16, 32, 48, 63}, and freezes `configs/drec_spec_v1.json`.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from adaptivetokstream.backends.upstream import ROOT, checkout, sha256
from adaptivetokstream.drec.spec import DrecModelSpec, DrecSpec, save_drec_spec
from adaptivetokstream.drec.tables import (
    INT16_MAX,
    canonical_bit_estimator_cdf,
    canonical_gaussian_cdf,
    scale_lut_u8,
    tensor_bytes_sha256,
    wsilu_lut_q2_13,
)

TRAIN_CLIPS = ("car-turn", "mallard-fly", "surf", "train")
CALIBRATION_QPS = (0, 16, 32, 48, 63)
HEADROOM = 4.0
MIN_BITS = 4
MAX_BITS = 14


def _frac_bits(peak: float, *, headroom: float = HEADROOM) -> int:
    if peak < 1e-6:
        return MAX_BITS
    bits = math.floor(math.log2(INT16_MAX / (headroom * peak)))
    return max(MIN_BITS, min(MAX_BITS, bits))


class RangeRecorder:
    """Attach forward hooks to every submodule in a PyTorch DCVC model."""

    def __init__(self, model: Any, prefixes: tuple[str, ...]):
        self.peaks: dict[str, float] = {}
        self.handles: list[Any] = []
        for name, module in model.named_modules():
            if not name or not any(name == p or name.startswith(p + ".") for p in prefixes):
                continue
            self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            self._record_obj(name, out)

        return _hook

    def _record_obj(self, name: str, obj: Any) -> None:
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                self._record_obj(f"{name}.{idx}", item)
            return
        if hasattr(obj, "detach"):
            val = float(obj.detach().abs().max().item())
            if val > self.peaks.get(name, 0.0):
                self.peaks[name] = val

    def record_tensor(self, name: str, tensor: Any) -> None:
        self._record_obj(name, tensor)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _load_dcvc_models(dcvc_root: Path):
    if str(dcvc_root) not in sys.path:
        sys.path.insert(0, str(dcvc_root))
    from third_party.DCVC.src.models.image_model import DMCI
    from third_party.DCVC.src.models.video_model_ht import DMC as HT
    from third_party.DCVC.src.models.video_model_ld import DMC as LD
    from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict
    from third_party.DCVC.src.utils.transforms import rgb2ycbcr

    return DMCI, LD, HT, ModelStructure, get_state_dict, rgb2ycbcr


def _load_ckpt_into(model: Any, path: Path, get_state_dict: Any, torch: Any) -> dict[str, Any]:
    model.eval().requires_grad_(False)
    sd = get_state_dict(path)
    for extra in ("pht_prefix_bias", "pht_prefix_scale"):
        if extra in sd and not hasattr(model, extra):
            model.register_parameter(extra, torch.nn.Parameter(torch.empty_like(sd[extra]), requires_grad=False))
    model.load_state_dict(sd, strict=True)
    return sd


def _pad16(x: Any, torch: Any) -> Any:
    h, w = x.shape[-2:]
    pb = (-h) % 16
    pr = (-w) % 16
    if pb == 0 and pr == 0:
        return x
    return torch.nn.functional.pad(x, (0, pr, 0, pb), mode="replicate")


def _pad4(x: Any, torch: Any) -> Any:
    h, w = x.shape[-2:]
    pb = (-h) % 4
    pr = (-w) % 4
    if pb == 0 and pr == 0:
        return x
    return torch.nn.functional.pad(x, (0, pr, 0, pb), mode="replicate")


def _calibrate_intra(
    intra_path: Path,
    clips: list[np.ndarray],
    dcvc_root: Path,
    device: str,
) -> tuple[DrecModelSpec, np.ndarray, np.ndarray]:
    import torch

    DMCI, _, _, _, get_state_dict, rgb2ycbcr = _load_dcvc_models(dcvc_root)
    model = DMCI()
    sd = _load_ckpt_into(model, intra_path, get_state_dict, torch)
    z_cdf, z_len = canonical_bit_estimator_cdf(
        sd["bit_estimator_z.h"].cpu().numpy(),
        sd["bit_estimator_z.b"].cpu().numpy(),
        sd["bit_estimator_z.a"].cpu().numpy(),
    )
    model = model.to(device=device, dtype=torch.float32)
    prefixes = (
        "hyper_dec",
        "y_prior_fusion",
        "y_spatial_prior_reduction",
        "y_spatial_prior_adaptor_1",
        "y_spatial_prior_adaptor_2",
        "y_spatial_prior_adaptor_3",
        "y_spatial_prior",
        "dec",
    )
    rec = RangeRecorder(model, prefixes)
    with torch.inference_mode():
        for clip in clips:
            for frame_idx in (0, 15):
                rgb = torch.from_numpy(clip[frame_idx : frame_idx + 1]).to(device, dtype=torch.float32) / 255.0
                yuv = _pad16(rgb2ycbcr(rgb) - 0.5, torch)
                for qp in CALIBRATION_QPS:
                    qp_t = torch.tensor([qp], device=device, dtype=torch.int32)
                    q_enc = model.index_select_dim0(model.q_scale_enc, qp_t)
                    q_dec = model.index_select_dim0(model.q_scale_dec, qp_t)
                    qy_enc = model.index_select_dim0(model.q_scale_y_enc, qp_t)
                    qy_dec = model.index_select_dim0(model.q_scale_y_dec, qp_t)
                    y = model.enc(yuv, q_enc)
                    z = model.hyper_enc(_pad4(y, torch))
                    z_hat = torch.round(z).clamp(-64.0, 63.0)
                    rec.record_tensor("z_hat", z_hat)
                    hp = model.hyper_dec(z_hat)
                    params = model.y_prior_fusion(hp)[:, :, : y.shape[2], : y.shape[3]]
                    scales, means = params.chunk(2, 1)
                    rec.record_tensor("prior.scales", scales)
                    rec.record_tensor("prior.means", means)
                    _, y_q, y_hat, _ = model.forward_prior_4x(
                        y, qy_enc, qy_dec, params,
                        model.y_spatial_prior_reduction,
                        model.y_spatial_prior_adaptor_1,
                        model.y_spatial_prior_adaptor_2,
                        model.y_spatial_prior_adaptor_3,
                        model.y_spatial_prior,
                    )
                    rec.record_tensor("y_q", y_q)
                    rec.record_tensor("y_hat_final", y_hat)
                    rec.record_tensor("y_hat_unscaled", y_hat / qy_dec.clamp(min=1e-4))
                    x_hat = model.dec(y_hat, q_dec)
                    rec.record_tensor("x_hat", x_hat)
                    rec.record_tensor("q_scale_dec", q_dec)
                    rec.record_tensor("q_scale_y_dec", qy_dec)
    rec.close()
    act_bits = {k: _frac_bits(v) for k, v in sorted(rec.peaks.items())}
    act_bits["z_hat"] = 8
    act_bits["x_hat_unshuffled"] = 14
    spec = DrecModelSpec(
        kind="intra",
        checkpoint_sha256=sha256(intra_path),
        z_cdf_sha256=tensor_bytes_sha256(z_cdf),
        z_lengths_sha256=tensor_bytes_sha256(z_len),
        activation_bits=act_bits,
        observed_max={k: round(v, 6) for k, v in sorted(rec.peaks.items())},
    )
    return spec, z_cdf, z_len


def _run_ld_step(model: Any, yuv: Any, qp: int, reset: bool, rec: RangeRecorder, torch: Any) -> None:
    qp_t = torch.tensor([qp], device=yuv.device, dtype=torch.int32)
    q_enc = model.index_select_dim0(model.q_encoder, qp_t)
    q_dec = model.index_select_dim0(model.q_decoder, qp_t)
    q_feat = model.index_select_dim0(model.q_feature, qp_t)
    rec.record_tensor("q_decoder", q_dec)
    rec.record_tensor("q_feature", q_feat)
    if model.memory is None:
        model.memory = model.feature_adaptor_i(model.ref_feature)
    else:
        model.memory = model.feature_adaptor_m(model.memory, model.ref_feature)
    rec.record_tensor("memory", model.memory)
    model.ctx = model.feature_extractor(model.memory)
    rec.record_tensor("ctx", model.ctx)
    y = model.encoder(yuv, model.ctx, q_enc)
    z = model.hyper_encoder(_pad4(y, torch))
    z_hat = torch.round(z).clamp(-64.0, 63.0)
    rec.record_tensor("z_hat", z_hat)
    tp = model.temporal_prior_encoder(model.memory)
    rec.record_tensor("temporal_params", tp)
    tp_q = tp * q_feat
    rec.record_tensor("temporal_params_q", tp_q)
    hp = model.hyper_decoder(z_hat)[:, :, : tp.shape[2], : tp.shape[3]]
    common = model.y_prior_fusion.conv(torch.cat((hp, tp_q), dim=1))
    q_step, scales, means = common.chunk(3, 1)
    rec.record_tensor("common.q_dec", q_step)
    rec.record_tensor("common.scales", scales)
    rec.record_tensor("common.means", means)
    q_clamped = torch.clamp(q_step, min=0.5)
    y_norm = y / q_clamped
    m0 = torch.zeros_like(y_norm, dtype=torch.bool)
    m0[:, : y_norm.shape[1] // 2, 0::2, 0::2] = True
    m0[:, : y_norm.shape[1] // 2, 1::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 0::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 1::2, 0::2] = True
    m1 = ~m0
    yq0 = torch.round((y_norm - means) * m0).clamp(-128, 127)
    yh0 = (yq0 + means) * m0
    rec.record_tensor("y_hat_part", yh0)
    means1 = model.y_spatial_prior(yh0, common)
    yq1 = torch.round((y_norm - means1) * m1).clamp(-128, 127)
    yh_pre = yh0 + (yq1 + means1) * m1
    rec.record_tensor("y_hat_pre_mul", yh_pre)
    y_hat = yh_pre * q_clamped
    rec.record_tensor("y_hat_final", y_hat)
    feat = model.decoder(y_hat, model.ctx, q_dec)
    rec.record_tensor("feature_p", feat)
    if reset:
        feat_i = model.recon_head(feat, for_reset=True)
        rec.record_tensor("feature_i_reset", feat_i)
        model.ref_feature = feat_i
        model.memory = None
    else:
        model.ref_feature = feat


def _run_hts_step(model: Any, yuv: Any, qp: int, reset: bool, rec: RangeRecorder, torch: Any) -> None:
    qp_t = torch.tensor([qp], device=yuv.device, dtype=torch.int32)
    q_enc = model.index_select_dim0(model.q_encoder, qp_t)
    q_dec = model.index_select_dim0(model.q_decoder, qp_t)
    q_feat = model.index_select_dim0(model.q_feature, qp_t)
    rec.record_tensor("q_decoder", q_dec)
    rec.record_tensor("q_feature", q_feat)
    if model.memory is None:
        model.memory = model.feature_adaptor_i(model.ref_feature)
    else:
        model.memory = model.feature_adaptor_m(model.memory, model.ref_feature)
    rec.record_tensor("memory", model.memory)
    model.ctx = model.feature_extractor(model.memory)
    rec.record_tensor("ctx", model.ctx)
    y = model.encoder(yuv, model.ctx, q_enc)
    z = model.hyper_encoder(_pad4(y, torch))
    z_hat = torch.round(z).clamp(-64.0, 63.0)
    rec.record_tensor("z_hat", z_hat)
    t_in = model.memory * q_feat
    rec.record_tensor("temporal_input", t_in)
    tp = model.temporal_prior_encoder(model.memory, q_feat)
    rec.record_tensor("temporal_params", tp)
    hp = model.hyper_decoder(z_hat)[:, :, : tp.shape[2], : tp.shape[3]]
    common = model.y_prior_fusion.conv(torch.cat((hp, tp), dim=1))
    q_step, scales, means0 = common.chunk(3, 1)
    rec.record_tensor("common.q_dec", q_step)
    rec.record_tensor("common.scales", scales)
    rec.record_tensor("common.means", means0)
    q_clamped = torch.clamp(q_step, min=0.5)
    y_norm = y / q_clamped
    reduced = model.y_spatial_prior_reduction(common)
    c4 = y_norm.shape[1] // 4
    base = [
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((1, 1), (1, 0), (0, 1), (0, 0)),
        ((1, 0), (1, 1), (0, 0), (0, 1)),
        ((0, 1), (0, 0), (1, 1), (1, 0)),
    ]
    masks = []
    for perm in base:
        m = torch.zeros_like(y_norm, dtype=torch.bool)
        for g, (ry, rx) in enumerate(perm):
            m[:, g * c4 : (g + 1) * c4, ry::2, rx::2] = True
        masks.append(m)
    yq0 = torch.round((y_norm - means0) * masks[0]).clamp(-128, 127)
    yh = (yq0 + means0) * masks[0]
    rec.record_tensor("y_hat_part", yh)
    adaptors = (
        model.y_spatial_prior_adaptor_1,
        model.y_spatial_prior_adaptor_2,
        model.y_spatial_prior_adaptor_3,
    )
    for idx, adaptor in enumerate(adaptors, start=1):
        means_i = model.y_spatial_prior(adaptor(yh, reduced))
        yqi = torch.round((y_norm - means_i) * masks[idx]).clamp(-128, 127)
        yh = yh + (yqi + means_i) * masks[idx]
        rec.record_tensor("y_hat_pre_mul", yh)
    y_hat = yh * q_clamped
    rec.record_tensor("y_hat_final", y_hat)
    feat = model.decoder(y_hat, model.ctx, q_dec)
    rec.record_tensor("feature_p", feat)
    if reset:
        feat_i = model.recon_head(feat, for_reset=True)
        rec.record_tensor("feature_i_reset", feat_i)
        model.ref_feature = feat_i
        model.memory = None
    else:
        model.ref_feature = feat


def _calibrate_video(
    kind: str,
    video_path: Path,
    clips: list[np.ndarray],
    dcvc_root: Path,
    device: str,
) -> tuple[DrecModelSpec, np.ndarray, np.ndarray]:
    import torch

    _, LD, HT, ModelStructure, get_state_dict, rgb2ycbcr = _load_dcvc_models(dcvc_root)
    is_ld = kind.endswith("ld")
    model = LD() if is_ld else HT(ModelStructure("hts"))
    sd = _load_ckpt_into(model, video_path, get_state_dict, torch)
    z_cdf, z_len = canonical_bit_estimator_cdf(
        sd["bit_estimator_z.h"].cpu().numpy(),
        sd["bit_estimator_z.b"].cpu().numpy(),
        sd["bit_estimator_z.a"].cpu().numpy(),
    )
    model = model.to(device=device, dtype=torch.float32)
    prefixes = (
        "feature_adaptor_i",
        "feature_adaptor_m",
        "feature_extractor",
        "temporal_prior_encoder",
        "hyper_decoder",
        "y_prior_fusion",
        "y_spatial_prior_reduction",
        "y_spatial_prior_adaptor_1",
        "y_spatial_prior_adaptor_2",
        "y_spatial_prior_adaptor_3",
        "y_spatial_prior",
        "decoder",
        "recon_head",
    )
    rec = RangeRecorder(model, prefixes)
    if "pht_prefix_bias" in sd:
        rec.record_tensor("pht_prefix_bias", sd["pht_prefix_bias"])
        rec.record_tensor("pht_prefix_scale", sd["pht_prefix_scale"] * sd["q_decoder"][:, None, :])
    with torch.inference_mode():
        for clip in clips:
            for qp in CALIBRATION_QPS:
                rgb0 = torch.from_numpy(clip[0:1]).to(device, dtype=torch.float32) / 255.0
                yuv0 = _pad16(rgb2ycbcr(rgb0) - 0.5, torch)
                model.clear_dpb()
                model.ref_feature = torch.nn.functional.pixel_unshuffle(yuv0, 8)
                rec.record_tensor("feature_i_input", model.ref_feature)
                if is_ld:
                    for step_idx in range(1, 5):
                        rgbt = torch.from_numpy(clip[step_idx : step_idx + 1]).to(device, dtype=torch.float32) / 255.0
                        yuvt = _pad16(rgb2ycbcr(rgbt) - 0.5, torch)
                        _run_ld_step(model, yuvt, qp, step_idx == 3, rec, torch)
                else:
                    for unit_idx in range(2):
                        s = 1 + unit_idx * 8
                        rgbt = torch.from_numpy(clip[s : s + 8]).to(device, dtype=torch.float32) / 255.0
                        yuvt = _pad16(rgb2ycbcr(rgbt) - 0.5, torch)
                        packed = yuvt.reshape(1, 24, *yuvt.shape[-2:])
                        _run_hts_step(model, packed, qp, unit_idx == 1, rec, torch)
    rec.close()
    act_bits = {k: _frac_bits(v) for k, v in sorted(rec.peaks.items())}
    act_bits["z_hat"] = 8
    act_bits["feature_i_input"] = 14
    spec = DrecModelSpec(
        kind=kind,
        checkpoint_sha256=sha256(video_path),
        z_cdf_sha256=tensor_bytes_sha256(z_cdf),
        z_lengths_sha256=tensor_bytes_sha256(z_len),
        activation_bits=act_bits,
        observed_max={k: round(v, 6) for k, v in sorted(rec.peaks.items())},
    )
    return spec, z_cdf, z_len


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts/data/calibration")
    parser.add_argument(
        "--official-dir",
        type=Path,
        default=Path(os.environ.get("ATS_OFFICIAL_WEIGHTS", "/home/whisperliang/CP-AdapTok/checkpoints")),
    )
    parser.add_argument(
        "--ordered-dir",
        type=Path,
        default=Path(os.environ.get("ATS_ORDERED_WEIGHTS", "/home/whisperliang/CP-AdapTok/.build/pht-tok/checkpoints")),
    )
    parser.add_argument("--spec-out", type=Path, default=ROOT / "configs/drec_spec_v1.json")
    parser.add_argument("--tables-out", type=Path, default=ROOT / "artifacts/portable/assets/drec_tables_v1.npz")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    clips = [np.array(np.load(args.data_dir / name / "frames.npy", mmap_mode="r")[:17]) for name in TRAIN_CLIPS]
    dcvc_root = checkout("ordered")
    g_cdf, g_len = canonical_gaussian_cdf()
    wsilu = wsilu_lut_q2_13()
    scale_luts = {str(bits): scale_lut_u8(bits) for bits in range(MIN_BITS, MAX_BITS + 1)}

    models: dict[str, DrecModelSpec] = {}
    npz_arrays: dict[str, np.ndarray] = {
        "gaussian_cdf": g_cdf,
        "gaussian_lengths": g_len,
        "wsilu_lut_q2_13": wsilu,
        **{f"scale_lut_b{b}": arr for b, arr in scale_luts.items()},
    }

    intra_spec, iz_cdf, iz_len = _calibrate_intra(
        args.official_dir / "cvpr2026_image.pth.tar", clips, dcvc_root, args.device
    )
    models[intra_spec.checkpoint_sha256] = intra_spec
    npz_arrays[f"z_cdf_{intra_spec.checkpoint_sha256[:12]}"] = iz_cdf
    npz_arrays[f"z_len_{intra_spec.checkpoint_sha256[:12]}"] = iz_len

    video_targets: list[tuple[str, Path]] = [
        ("official_ld", args.official_dir / "cvpr2026_video_ld.pth.tar"),
        ("official_hts", args.official_dir / "cvpr2026_video_hts.pth.tar"),
        ("a3_ld", args.ordered_dir / "a3/cvpr2026_video_ld.pth.tar"),
        ("a3_hts", args.ordered_dir / "a3/cvpr2026_video_hts.pth.tar"),
    ]
    a4_ld = args.ordered_dir / "a4/cvpr2026_video_ld.pth.tar"
    a4_hts = args.ordered_dir / "a4/cvpr2026_video_hts.pth.tar"
    if a4_ld.is_file():
        video_targets.append(("a4_ld", a4_ld))
    if a4_hts.is_file():
        video_targets.append(("a4_hts", a4_hts))

    for kind, ckpt_path in video_targets:
        spec, z_cdf, z_len = _calibrate_video(kind, ckpt_path, clips, dcvc_root, args.device)
        models[spec.checkpoint_sha256] = spec
        npz_arrays[f"z_cdf_{spec.checkpoint_sha256[:12]}"] = z_cdf
        npz_arrays[f"z_len_{spec.checkpoint_sha256[:12]}"] = z_len
        print(f"[calibrated] {kind} ({spec.checkpoint_sha256[:12]}): {len(spec.activation_bits)} tensors")

    full_spec = DrecSpec(
        version="drec-v1",
        headroom_multiplier=HEADROOM,
        min_frac_bits=MIN_BITS,
        max_frac_bits=MAX_BITS,
        wsilu_lut_sha256=tensor_bytes_sha256(wsilu),
        gaussian_cdf_sha256=tensor_bytes_sha256(g_cdf),
        gaussian_lengths_sha256=tensor_bytes_sha256(g_len),
        scale_lut_sha256={b: tensor_bytes_sha256(arr) for b, arr in scale_luts.items()},
        calibration_audit={
            "train_clips": list(TRAIN_CLIPS),
            "qps": list(CALIBRATION_QPS),
            "train_frames_per_clip": 17,
            "validation_pixel_reads": 0,
            "test_pixel_reads": 0,
            "optimizer_updates": 0,
        },
        models=models,
        spec_sha256="",
    )
    digest = save_drec_spec(full_spec, args.spec_out)
    args.tables_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.tables_out, **npz_arrays)
    print(f"Wrote {args.spec_out} (sha256={digest[:16]}...) and {args.tables_out}")


if __name__ == "__main__":
    main()
