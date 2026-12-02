"""Deterministic CPU float64 weight & CDF packer for DREC CUDA proxies.

Zero GPU floating-point operations are performed during model initialization.
All weights, folded DCB biases, per-channel shifts, QP scale vectors, and
canonical CDF tables are constructed deterministically on CPU and uploaded as
exact integer tensors.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .spec import DrecModelSpec, DrecSpec
from .tables import (
    INT16_MAX,
    INT16_MIN,
    canonical_bit_estimator_cdf,
    canonical_gaussian_cdf,
    fold_dcb_bias_cpu,
    quantize_conv_weights_cpu,
    scale_lut_u8,
    skip_threshold_int,
    tensor_bytes_sha256,
    wsilu_lut_q2_13,
)


def _np_f64(tensor: Any) -> np.ndarray:
    arr = tensor if isinstance(tensor, np.ndarray) else tensor.detach().cpu().numpy()
    return arr.astype(np.float64, copy=False)


def _quant_1d_i16(arr: np.ndarray, bits: int) -> np.ndarray:
    scaled = np.rint(np.asarray(arr, dtype=np.float64) * float(1 << bits))
    return np.clip(scaled, INT16_MIN, INT16_MAX).astype(np.int16)


def _split_i16_limbs(w_i16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = np.ascontiguousarray(w_i16.reshape(w_i16.shape[0], -1))
    w_hi = (flat >> 8).astype(np.int8)
    w_lo = (flat & 0xFF).astype(np.uint8)
    return w_hi, w_lo


def _pack_conv1x1(
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    weight: np.ndarray,
    bias: np.ndarray | None,
    in_groups: list[tuple[int, int]],
    out_groups: list[tuple[int, int]],
    *,
    has_wsilu: bool = False,
) -> None:
    w_i16, w_shift, b_i64, b_in_ref = quantize_conv_weights_cpu(weight, bias, in_groups)
    w_hi, w_lo = _split_i16_limbs(w_i16)
    cout = w_i16.shape[0]
    shift_out = np.empty(cout, dtype=np.int8)
    offset = 0
    for ch, b_out in out_groups:
        s = b_in_ref + w_shift[offset : offset + ch].astype(np.int32) - int(b_out)
        shift_out[offset : offset + ch] = np.clip(s, -32, 60).astype(np.int8)
        offset += ch
    if offset != cout:
        raise ValueError(f"{prefix}: output groups {offset} != Cout {cout}")
    tensors[prefix + "w_hi"] = w_hi
    tensors[prefix + "w_lo"] = w_lo
    tensors[prefix + "bias_i64"] = b_i64
    tensors[prefix + "shift_out"] = shift_out
    ints[prefix + "b_out"] = int(out_groups[0][1])
    if has_wsilu:
        sq = b_in_ref + w_shift.astype(np.int32) - 13
        tensors[prefix + "shift_q13"] = np.clip(sq, -32, 60).astype(np.int8)


def _pack_d3x3(
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    weight: np.ndarray,
    b_in: int,
    b_out: int,
) -> None:
    # weight: [C, 1, 3, 3] -> store [9, C] int16
    w64 = np.asarray(weight, dtype=np.float64)[:, 0, :, :]  # [C, 3, 3]
    c_num = w64.shape[0]
    w_i16 = np.empty((9, c_num), dtype=np.int16)
    shift_out = np.empty(c_num, dtype=np.int8)
    for c in range(c_num):
        flat = w64[c].reshape(9)
        peak = float(np.max(np.abs(flat)))
        bw = 15 if peak < 1e-12 else math.floor(math.log2(INT16_MAX / peak))
        bw = max(0, min(20, bw))
        q = np.clip(np.rint(flat * float(1 << bw)), INT16_MIN, INT16_MAX).astype(np.int16)
        w_i16[:, c] = q
        shift_out[c] = np.int8(b_in + bw - b_out)
    tensors[prefix + "w_i16"] = w_i16
    tensors[prefix + "shift_out"] = shift_out
    ints[prefix + "b_out"] = int(b_out)


def _bit(model_spec: DrecModelSpec, key: str, default: int) -> int:
    return int(model_spec.activation_bits.get(key, default))


def _pack_dcb(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    in_groups: list[tuple[int, int]],
    b_out: int,
) -> int:
    """Pack a DepthConvBlockProxy at `prefix` (with trailing dot)."""
    base = prefix.rstrip(".")
    has_adaptor = (prefix + "adaptor.weight") in sd
    ints[prefix + "b_in"] = int(in_groups[0][1])

    if has_adaptor:
        w_ad = _np_f64(sd[prefix + "adaptor.weight"])
        b_ad = _np_f64(sd[prefix + "adaptor.bias"])
        b_sc = _bit(spec, f"{base}.adaptor", b_out)
        _pack_conv1x1(tensors, ints, prefix + "adaptor.", w_ad, b_ad, in_groups, [(w_ad.shape[0], b_sc)])
        c_mid = w_ad.shape[0]
    else:
        if len({b for _, b in in_groups}) != 1:
            raise ValueError(f"{prefix}: no-adaptor DCB requires uniform input frac_bits")
        b_sc = int(in_groups[0][1])
        c_mid = sum(ch for ch, _ in in_groups)

    w_dc0 = _np_f64(sd[prefix + "dc.0.weight"])
    b_dc0 = _np_f64(sd[prefix + "dc.0.bias"])
    b_dc1 = _bit(spec, f"{base}.dc.1", _bit(spec, f"{base}.dc.0", b_sc))
    _pack_conv1x1(
        tensors, ints, prefix + "dc.0.", w_dc0, b_dc0,
        [(c_mid, b_sc)], [(w_dc0.shape[0], b_dc1)], has_wsilu=True,
    )

    w_dc2 = _np_f64(sd[prefix + "dc.2.weight"])
    b_dc2 = _np_f64(sd[prefix + "dc.2.bias"])
    b_dcd = _bit(spec, f"{base}.dc.2", b_dc1)
    _pack_d3x3(tensors, ints, prefix + "dc.2.", w_dc2, b_dc1, b_dcd)

    w_dc3 = _np_f64(sd[prefix + "dc.3.weight"])
    b_dc3 = fold_dcb_bias_cpu(b_dc2, w_dc3, _np_f64(sd[prefix + "dc.3.bias"]))
    b_sc2 = _bit(spec, f"{base}.dc.3", b_out)
    b_sc2 = min(b_sc2, b_sc, b_out)
    _pack_conv1x1(
        tensors, ints, prefix + "dc.3.", w_dc3, b_dc3,
        [(w_dc3.shape[1], b_dcd)], [(w_dc3.shape[0], b_sc2)],
    )

    w_ffn0 = _np_f64(sd[prefix + "ffn.0.weight"])
    b_ffn0 = _np_f64(sd[prefix + "ffn.0.bias"])
    b_ffn1 = _bit(spec, f"{base}.ffn.1", _bit(spec, f"{base}.ffn.0", b_sc2))
    _pack_conv1x1(
        tensors, ints, prefix + "ffn.0.", w_ffn0, b_ffn0,
        [(c_mid, b_sc2)], [(w_ffn0.shape[0], b_ffn1)], has_wsilu=True,
    )

    w_ffn2 = _np_f64(sd[prefix + "ffn.2.weight"])
    b_ffn2 = _np_f64(sd[prefix + "ffn.2.bias"])
    _pack_conv1x1(
        tensors, ints, prefix + "ffn.2.", w_ffn2, b_ffn2,
        [(w_ffn2.shape[1], b_ffn1)], [(w_ffn2.shape[0], b_out)],
    )
    return b_out


def _pack_subpel(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    b_in: int,
    b_out: int | None = None,
) -> int:
    base = prefix.rstrip(".")
    w = _np_f64(sd[prefix + "conv.0.weight"])
    b = _np_f64(sd[prefix + "conv.0.bias"]) if (prefix + "conv.0.bias") in sd else None
    target = _bit(spec, f"{base}.conv.0", b_in) if b_out is None else b_out
    _pack_conv1x1(tensors, ints, prefix + "conv.0.", w, b, [(w.shape[1], b_in)], [(w.shape[0], target)])
    return target


def _pack_res_up(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    b_in: int,
    b_out: int,
) -> int:
    b_up = _pack_subpel(sd, spec, tensors, ints, prefix + "up.", b_in)
    c_mid = _np_f64(sd[prefix + "up.conv.0.weight"]).shape[0] // 4
    return _pack_dcb(sd, spec, tensors, ints, prefix + "conv.", [(c_mid, b_up)], b_out)


def _pack_res_down(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    b_in: int,
    b_out: int,
) -> int:
    base = prefix.rstrip(".")
    w = _np_f64(sd[prefix + "down.weight"])
    b = _np_f64(sd[prefix + "down.bias"])
    b_down = _bit(spec, f"{base}.down", b_in)
    _pack_conv1x1(tensors, ints, prefix + "down.", w, b, [(w.shape[1], b_in)], [(w.shape[0], b_down)])
    return _pack_dcb(sd, spec, tensors, ints, prefix + "conv.", [(w.shape[0], b_down)], b_out)


def inject_canonical_cdfs(model: Any, model_spec: DrecModelSpec, drec_spec: DrecSpec, skip_thres: float) -> None:
    """Replace GPU-generated CDFs on a DCVC model with verified canonical CPU int32 CDFs."""
    import torch

    g_cdf, g_len = canonical_gaussian_cdf()
    if tensor_bytes_sha256(g_cdf) != drec_spec.gaussian_cdf_sha256:
        raise ValueError("canonical Gaussian CDF digest mismatch")
    sd = model.state_dict()
    z_cdf, z_len = canonical_bit_estimator_cdf(
        sd["bit_estimator_z.h"].detach().cpu().numpy(),
        sd["bit_estimator_z.b"].detach().cpu().numpy(),
        sd["bit_estimator_z.a"].detach().cpu().numpy(),
    )
    if tensor_bytes_sha256(z_cdf) != model_spec.z_cdf_sha256:
        raise ValueError("canonical BitEstimator CDF digest mismatch")

    model.bit_estimator_z.entropy_coder = model.entropy_coder
    model.bit_estimator_z.set_cdf_info(torch.from_numpy(z_cdf.copy()), torch.from_numpy(z_len.copy()))
    model.entropy_coder.set_cdf(*model.bit_estimator_z.get_cdf_info(), 0)

    model.gaussian_encoder.entropy_coder = model.entropy_coder
    model.gaussian_encoder.skip_thres = skip_thres
    model.gaussian_encoder.set_cdf_info(torch.from_numpy(g_cdf.copy()), torch.from_numpy(g_len.copy()))
    model.entropy_coder.set_cdf(*model.gaussian_encoder.get_cdf_info(), 1)


def upload_global_luts(cuda_ext: Any, drec_spec: DrecSpec, scale_bits: int, device: Any) -> None:
    import torch

    wsilu = wsilu_lut_q2_13()
    if tensor_bytes_sha256(wsilu) != drec_spec.wsilu_lut_sha256:
        raise ValueError("WSiLU LUT digest mismatch")
    cuda_ext.drec_set_wsilu_lut(torch.from_numpy(wsilu.copy()).to(device))

    s_lut = scale_lut_u8(scale_bits)
    if tensor_bytes_sha256(s_lut) != drec_spec.scale_lut_sha256[str(scale_bits)]:
        raise ValueError(f"Scale LUT digest mismatch for b={scale_bits}")
    cuda_ext.drec_set_scale_lut(scale_bits, torch.from_numpy(s_lut.copy()).to(device))


def _to_cuda_map(tensors: dict[str, np.ndarray], device: Any) -> dict[str, Any]:
    import torch

    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in tensors.items()}


def pack_dmci_drec(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    skip_threshold: float,
    device: Any,
) -> tuple[dict[str, Any], dict[str, int]]:
    tensors: dict[str, np.ndarray] = {}
    ints: dict[str, int] = {}

    b_z = 8
    b_scales = 10
    b_means = _bit(spec, "prior.means", 6)
    b_yhat_pre = 6
    b_yhat_final = _bit(spec, "y_hat_final", 9)
    b_q_y_dec = _bit(spec, "q_scale_y_dec", 13)
    b_q_dec = _bit(spec, "q_scale_dec", 14)

    tensors["q_scale_dec_i16"] = _quant_1d_i16(_np_f64(sd["q_scale_dec"]), b_q_dec)
    tensors["q_scale_y_dec_i16"] = _quant_1d_i16(_np_f64(sd["q_scale_y_dec"]), b_q_y_dec)

    # hyper_dec
    b0 = _pack_res_up(sd, spec, tensors, ints, "hyper_dec.conv.0.", b_z, _bit(spec, "hyper_dec.conv.0", 9))
    b1 = _pack_res_up(sd, spec, tensors, ints, "hyper_dec.conv.1.", b0, _bit(spec, "hyper_dec.conv.1", 9))
    b_hp = _pack_dcb(sd, spec, tensors, ints, "hyper_dec.conv.2.", [(128, b1)], _bit(spec, "hyper_dec.conv.2", 9))

    # y_prior_fusion -> [scales(256), means(256)]
    bp0 = _pack_dcb(sd, spec, tensors, ints, "y_prior_fusion.conv.0.", [(256, b_hp)], _bit(spec, "y_prior_fusion.conv.0", 9))
    bp1 = _pack_dcb(sd, spec, tensors, ints, "y_prior_fusion.conv.1.", [(512, bp0)], _bit(spec, "y_prior_fusion.conv.1", 9))
    bp2 = _pack_dcb(sd, spec, tensors, ints, "y_prior_fusion.conv.2.", [(512, bp1)], _bit(spec, "y_prior_fusion.conv.2", 9))
    _pack_conv1x1(
        tensors, ints, "y_prior_fusion.conv.3.",
        _np_f64(sd["y_prior_fusion.conv.3.weight"]), _np_f64(sd["y_prior_fusion.conv.3.bias"]),
        [(512, bp2)], [(256, b_scales), (256, b_means)],
    )

    # y_spatial_prior_reduction: [scales(256), means(256)] -> 256
    b_red = _bit(spec, "y_spatial_prior_reduction", 9)
    _pack_conv1x1(
        tensors, ints, "y_spatial_prior_reduction.",
        _np_f64(sd["y_spatial_prior_reduction.weight"]), _np_f64(sd["y_spatial_prior_reduction.bias"]),
        [(256, b_scales), (256, b_means)], [(256, b_red)],
    )

    # spatial prior adaptors 1..3 (all share output scale b_adapt_out)
    b_adapt = min(
        _bit(spec, "y_spatial_prior_adaptor_1", 9),
        _bit(spec, "y_spatial_prior_adaptor_2", 9),
        _bit(spec, "y_spatial_prior_adaptor_3", 9),
    )
    for idx in (1, 2, 3):
        _pack_dcb(
            sd, spec, tensors, ints, f"y_spatial_prior_adaptor_{idx}.",
            [(256, b_yhat_pre), (256, b_red)], b_adapt,
        )

    # y_spatial_prior -> [scales(256), means(256)]
    bs0 = _pack_dcb(sd, spec, tensors, ints, "y_spatial_prior.conv.0.", [(512, b_adapt)], _bit(spec, "y_spatial_prior.conv.0", 9))
    bs1 = _pack_dcb(sd, spec, tensors, ints, "y_spatial_prior.conv.1.", [(512, bs0)], _bit(spec, "y_spatial_prior.conv.1", 9))
    bs2 = _pack_dcb(sd, spec, tensors, ints, "y_spatial_prior.conv.2.", [(512, bs1)], _bit(spec, "y_spatial_prior.conv.2", 9))
    _pack_conv1x1(
        tensors, ints, "y_spatial_prior.conv.3.",
        _np_f64(sd["y_spatial_prior.conv.3.weight"]), _np_f64(sd["y_spatial_prior.conv.3.bias"]),
        [(512, bs2)], [(256, b_scales), (256, b_means)],
    )

    # dec
    bd = _pack_res_up(sd, spec, tensors, ints, "dec.dec_1.0.", b_yhat_final, _bit(spec, "dec.dec_1.0", 9))
    for i in range(1, 13):
        bd = _pack_dcb(sd, spec, tensors, ints, f"dec.dec_1.{i}.", [(384, bd)], _bit(spec, f"dec.dec_1.{i}", 10))
    b_dec_pre_q = bd
    b_dec_post_q = min(11, bd + 1)
    b_dec2_out = 13
    _pack_dcb(sd, spec, tensors, ints, "dec.dec_2.", [(384, b_dec_post_q)], b_dec2_out)

    ints.update({
        "b_z": b_z,
        "b_scales": b_scales,
        "b_means": b_means,
        "b_yhat_pre": b_yhat_pre,
        "b_yhat_final": b_yhat_final,
        "b_q_y_dec": b_q_y_dec,
        "b_q_dec": b_q_dec,
        "b_dec_pre_q": b_dec_pre_q,
        "b_dec_post_q": b_dec_post_q,
        "b_dec2_out": b_dec2_out,
        "skip_thres_i16": skip_threshold_int(skip_threshold, b_scales),
    })
    return _to_cuda_map(tensors, device), ints


def _pack_video_quant_and_prefix(
    sd: dict[str, Any],
    tensors: dict[str, np.ndarray],
    b_q_decoder: int,
    b_q_feature: int,
    b_yhat_final: int,
) -> None:
    q_dec_f64 = _np_f64(sd["q_decoder"])
    tensors["q_decoder_i16"] = _quant_1d_i16(q_dec_f64, b_q_decoder)
    tensors["q_feature_i16"] = _quant_1d_i16(_np_f64(sd["q_feature"]), b_q_feature)
    if "pht_prefix_bias" in sd and "pht_prefix_scale" in sd:
        bias_f64 = _np_f64(sd["pht_prefix_bias"])
        scale_f64 = _np_f64(sd["pht_prefix_scale"])
        eff_scale = q_dec_f64[:, None, :] * scale_f64
        tensors["pht_prefix_bias_i16"] = _quant_1d_i16(bias_f64, b_yhat_final)
        tensors["pht_prefix_scale_i16"] = _quant_1d_i16(eff_scale, b_q_decoder)


def _pack_dcb_chain(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    prefix: str,
    count: int,
    first_in: list[tuple[int, int]],
    mid_ch: int,
    final_bit: int | None,
    default_bit: int = 10,
) -> int:
    cur = first_in[0][1]
    for i in range(count):
        in_g = first_in if i == 0 else [(mid_ch, cur)]
        out_b = final_bit if (final_bit is not None and i == count - 1) else _bit(spec, f"{prefix}{i}", default_bit)
        cur = _pack_dcb(sd, spec, tensors, ints, f"{prefix}{i}.", in_g, out_b)
    return cur


def _pack_video_context_and_prior(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    tensors: dict[str, np.ndarray],
    ints: dict[str, int],
    *,
    ch_m: int,
    ch_y: int,
    adaptor_m_len: int,
    b_feature_i: int,
    b_z: int,
    b_memory: int,
    b_ctx: int,
    b_feature_p: int,
    b_tp_src: int,
    b_tp_out: int,
    b_pf_in: int,
    b_q_dec_common: int,
    b_scales: int,
    b_means_common: int,
) -> None:
    _pack_dcb_chain(sd, spec, tensors, ints, "feature_adaptor_i.conv.", 4, [(192, b_feature_i)], ch_m, b_memory)
    _pack_dcb_chain(
        sd, spec, tensors, ints, "feature_adaptor_m.conv.", adaptor_m_len,
        [(ch_m, b_memory), (ch_m, b_feature_p)], ch_m, b_memory,
    )
    _pack_dcb_chain(sd, spec, tensors, ints, "feature_extractor.conv.", 5, [(ch_m, b_memory)], ch_m, b_ctx)
    _pack_res_down(sd, spec, tensors, ints, "temporal_prior_encoder.conv.", b_tp_src, b_tp_out)
    bh0 = _pack_res_up(sd, spec, tensors, ints, "hyper_decoder.conv.0.", b_z, _bit(spec, "hyper_decoder.conv.0", 9))
    bh1 = _pack_res_up(sd, spec, tensors, ints, "hyper_decoder.conv.1.", bh0, _bit(spec, "hyper_decoder.conv.1", 9))
    _pack_dcb(sd, spec, tensors, ints, "hyper_decoder.conv.2.", [(ch_y, bh1)], b_pf_in)
    cur = _pack_dcb_chain(sd, spec, tensors, ints, "y_prior_fusion.conv.", 3, [(ch_y * 3, b_pf_in)], ch_y * 3, None, 9)
    _pack_conv1x1(
        tensors, ints, "y_prior_fusion.conv.3.",
        _np_f64(sd["y_prior_fusion.conv.3.weight"]), _np_f64(sd["y_prior_fusion.conv.3.bias"]),
        [(ch_y * 3, cur)], [(ch_y, b_q_dec_common), (ch_y, b_scales), (ch_y, b_means_common)],
    )


def pack_dmc_ld_drec(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    skip_threshold: float,
    device: Any,
) -> tuple[dict[str, Any], dict[str, int]]:
    tensors: dict[str, np.ndarray] = {}
    ints: dict[str, int] = {}

    b_feature_i, b_z, b_scales = 13, 8, 10
    b_memory = _bit(spec, "memory", 10)
    b_ctx = _bit(spec, "ctx", 10)
    b_feature_p = _bit(spec, "feature_p", 10)
    b_q_dec_common = _bit(spec, "common.q_dec", 8)
    b_means_common = _bit(spec, "common.means", 7)
    b_means_spatial = _bit(spec, "y_spatial_prior.conv.2", b_means_common)
    b_yhat_pre = _bit(spec, "y_hat_pre_mul", 6)
    b_yhat_final = _bit(spec, "y_hat_final", 7)
    b_q_feature = _bit(spec, "q_feature", 14)
    b_q_decoder = _bit(spec, "q_decoder", 14)
    b_tp_in = _bit(spec, "temporal_params", 10)
    b_pf_in = min(_bit(spec, "temporal_params_q", 10), _bit(spec, "hyper_decoder.conv.2", 10))

    _pack_video_quant_and_prefix(sd, tensors, b_q_decoder, b_q_feature, b_yhat_final)
    _pack_video_context_and_prior(
        sd, spec, tensors, ints,
        ch_m=256, ch_y=128, adaptor_m_len=4,
        b_feature_i=b_feature_i, b_z=b_z, b_memory=b_memory, b_ctx=b_ctx, b_feature_p=b_feature_p,
        b_tp_src=b_memory, b_tp_out=b_tp_in, b_pf_in=b_pf_in,
        b_q_dec_common=b_q_dec_common, b_scales=b_scales, b_means_common=b_means_common,
    )

    bs0 = _pack_dcb(
        sd, spec, tensors, ints, "y_spatial_prior.conv.0.",
        [(128, b_yhat_pre), (128, b_q_dec_common), (128, b_scales), (128, b_means_common)],
        _bit(spec, "y_spatial_prior.conv.0", 9),
    )
    bs1 = _pack_dcb(sd, spec, tensors, ints, "y_spatial_prior.conv.1.", [(256, bs0)], _bit(spec, "y_spatial_prior.conv.1", 9))
    _pack_conv1x1(
        tensors, ints, "y_spatial_prior.conv.2.",
        _np_f64(sd["y_spatial_prior.conv.2.weight"]), _np_f64(sd["y_spatial_prior.conv.2.bias"]),
        [(256, bs1)], [(128, b_means_spatial)],
    )

    b_up = _pack_subpel(sd, spec, tensors, ints, "decoder.up.", b_yhat_final)
    cur = _pack_dcb_chain(sd, spec, tensors, ints, "decoder.conv1.", 3, [(256, b_up), (256, b_ctx)], 256, None)
    b_dec_pre_q = _bit(spec, "decoder.conv2", 10)
    _pack_conv1x1(
        tensors, ints, "decoder.conv2.",
        _np_f64(sd["decoder.conv2.weight"]), _np_f64(sd["decoder.conv2.bias"]),
        [(256, cur)], [(256, b_dec_pre_q)],
    )

    cur = _pack_dcb_chain(sd, spec, tensors, ints, "recon_head.conv.", 3, [(256, b_feature_p)], 256, None)
    _pack_conv1x1(
        tensors, ints, "recon_head.head.",
        _np_f64(sd["recon_head.head.weight"]), _np_f64(sd["recon_head.head.bias"]),
        [(256, cur)], [(192, b_feature_i)],
    )

    ints.update({
        "b_feature_i": b_feature_i, "b_z": b_z, "b_ctx": b_ctx, "b_feature_p": b_feature_p,
        "b_q_dec_common": b_q_dec_common, "b_scales": b_scales, "b_means_common": b_means_common,
        "b_means_spatial": b_means_spatial, "b_yhat_pre": b_yhat_pre, "b_yhat_final": b_yhat_final,
        "b_tp_in": b_tp_in, "b_tp_out": b_pf_in, "b_q_feature": b_q_feature,
        "b_q_decoder": b_q_decoder, "b_dec_pre_q": b_dec_pre_q,
        "skip_thres_i16": skip_threshold_int(skip_threshold, b_scales),
    })
    return _to_cuda_map(tensors, device), ints


def pack_dmc_hts_drec(
    sd: dict[str, Any],
    spec: DrecModelSpec,
    skip_threshold: float,
    device: Any,
) -> tuple[dict[str, Any], dict[str, int]]:
    tensors: dict[str, np.ndarray] = {}
    ints: dict[str, int] = {}

    b_feature_i, b_z, b_scales = 13, 8, 10
    b_memory = _bit(spec, "memory", 10)
    b_temporal_input = _bit(spec, "temporal_input", 10)
    b_ctx = _bit(spec, "ctx", 10)
    b_feature_p = _bit(spec, "feature_p", 11)
    b_q_dec_common = _bit(spec, "common.q_dec", 8)
    b_means_common = _bit(spec, "common.means", 6)
    b_means_spatial = _bit(spec, "y_spatial_prior.conv.3", b_means_common)
    b_yhat_pre = _bit(spec, "y_hat_pre_mul", 6)
    b_yhat_final = _bit(spec, "y_hat_final", 6)
    b_q_feature = _bit(spec, "q_feature", 14)
    b_q_decoder = _bit(spec, "q_decoder", 14)
    b_pf_in = min(_bit(spec, "temporal_params", 10), _bit(spec, "hyper_decoder.conv.2", 10))

    _pack_video_quant_and_prefix(sd, tensors, b_q_decoder, b_q_feature, b_yhat_final)
    _pack_video_context_and_prior(
        sd, spec, tensors, ints,
        ch_m=512, ch_y=256, adaptor_m_len=6,
        b_feature_i=b_feature_i, b_z=b_z, b_memory=b_memory, b_ctx=b_ctx, b_feature_p=b_feature_p,
        b_tp_src=b_temporal_input, b_tp_out=b_pf_in, b_pf_in=b_pf_in,
        b_q_dec_common=b_q_dec_common, b_scales=b_scales, b_means_common=b_means_common,
    )

    b_red = _bit(spec, "y_spatial_prior_reduction", 9)
    _pack_conv1x1(
        tensors, ints, "y_spatial_prior_reduction.",
        _np_f64(sd["y_spatial_prior_reduction.weight"]), _np_f64(sd["y_spatial_prior_reduction.bias"]),
        [(256, b_q_dec_common), (256, b_scales), (256, b_means_common)], [(256, b_red)],
    )
    b_adapt = min(_bit(spec, f"y_spatial_prior_adaptor_{i}", 9) for i in (1, 2, 3))
    for idx in (1, 2, 3):
        _pack_dcb(sd, spec, tensors, ints, f"y_spatial_prior_adaptor_{idx}.", [(256, b_yhat_pre), (256, b_red)], b_adapt)
    cur = _pack_dcb_chain(sd, spec, tensors, ints, "y_spatial_prior.conv.", 3, [(512, b_adapt)], 512, None, 9)
    _pack_conv1x1(
        tensors, ints, "y_spatial_prior.conv.3.",
        _np_f64(sd["y_spatial_prior.conv.3.weight"]), _np_f64(sd["y_spatial_prior.conv.3.bias"]),
        [(512, cur)], [(256, b_means_spatial)],
    )

    b_up = _pack_subpel(sd, spec, tensors, ints, "decoder.up.", b_yhat_final)
    b_dec_pre_q = _bit(spec, "decoder.conv1.6", 10)
    _pack_dcb_chain(sd, spec, tensors, ints, "decoder.conv1.", 7, [(512, b_up), (512, b_ctx)], 512, b_dec_pre_q)

    cur = _pack_dcb(sd, spec, tensors, ints, "recon_head.conv1.3.0.", [(512, b_feature_p)], _bit(spec, "recon_head.conv1.3.0", 10))
    cur = _pack_dcb_chain(sd, spec, tensors, ints, "recon_head.conv2.7.", 3, [(512, cur)], 256, None)
    _pack_conv1x1(
        tensors, ints, "recon_head.conv2.7.3.",
        _np_f64(sd["recon_head.conv2.7.3.weight"]), _np_f64(sd["recon_head.conv2.7.3.bias"]),
        [(256, cur)], [(192, b_feature_i)],
    )

    ints.update({
        "b_feature_i": b_feature_i, "b_z": b_z, "b_memory": b_memory,
        "b_temporal_input": b_temporal_input, "b_ctx": b_ctx, "b_feature_p": b_feature_p,
        "b_q_dec_common": b_q_dec_common, "b_scales": b_scales, "b_means_common": b_means_common,
        "b_means_spatial": b_means_spatial, "b_yhat_pre": b_yhat_pre, "b_yhat_final": b_yhat_final,
        "b_q_feature": b_q_feature, "b_q_decoder": b_q_decoder, "b_dec_pre_q": b_dec_pre_q,
        "skip_thres_i16": skip_threshold_int(skip_threshold, b_scales),
    })
    return _to_cuda_map(tensors, device), ints


def install_drec_proxies(
    networks: Any,
    intra_sha256: str,
    video_sha256: str,
    mode: str,
    skip_threshold: float,
    drec_spec: DrecSpec,
) -> None:
    """Install verified canonical CDFs and DREC INT16 CUDA proxies on a NativeNetworks pair."""
    import inference_extensions_cuda as cuda_ext

    intra_spec = drec_spec.for_checkpoint(intra_sha256)
    video_spec = drec_spec.for_checkpoint(video_sha256)

    inject_canonical_cdfs(networks.intra, intra_spec, drec_spec, skip_threshold)
    inject_canonical_cdfs(networks.video, video_spec, drec_spec, skip_threshold)

    device = next(networks.intra.parameters()).device
    upload_global_luts(cuda_ext, drec_spec, 10, device)

    intra_sd = networks.intra.add_cdf_to_state_dict(networks.intra.state_dict())
    intra_tensors, intra_ints = pack_dmci_drec(intra_sd, intra_spec, skip_threshold, device)
    intra_proxy = cuda_ext.DrecDMCIProxy()
    intra_proxy.set_drec_param(intra_sd, intra_tensors, intra_ints, skip_threshold)
    networks.intra.proxy = intra_proxy

    video_sd = networks.video.add_cdf_to_state_dict(networks.video.state_dict())
    if mode == "ld":
        vid_tensors, vid_ints = pack_dmc_ld_drec(video_sd, video_spec, skip_threshold, device)
        vid_proxy = cuda_ext.DrecDMCLDProxy()
    else:
        vid_tensors, vid_ints = pack_dmc_hts_drec(video_sd, video_spec, skip_threshold, device)
        vid_proxy = cuda_ext.DrecDMCHTSProxy()
    vid_proxy.set_drec_param(video_sd, vid_tensors, vid_ints, skip_threshold)
    networks.video.proxy = vid_proxy
