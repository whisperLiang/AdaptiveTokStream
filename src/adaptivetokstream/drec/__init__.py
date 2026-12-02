"""Deterministic Reference & Entropy Core (DREC) tables, specs, and CPU weight packing."""

from .spec import DrecModelSpec, DrecSpec, default_spec_path, load_drec_spec, save_drec_spec
from .tables import (
    INT16_MAX,
    INT16_MIN,
    canonical_bit_estimator_cdf,
    canonical_gaussian_cdf,
    fold_dcb_bias_cpu,
    pmf_to_quantized_cdf_exact,
    quantize_conv_weights_cpu,
    round_shift_rne,
    scale_lut_u8,
    skip_threshold_int,
    tensor_bytes_sha256,
    wsilu_lut_q2_13,
)

__all__ = [
    "INT16_MAX",
    "INT16_MIN",
    "DrecModelSpec",
    "DrecSpec",
    "canonical_bit_estimator_cdf",
    "canonical_gaussian_cdf",
    "default_spec_path",
    "fold_dcb_bias_cpu",
    "load_drec_spec",
    "pmf_to_quantized_cdf_exact",
    "quantize_conv_weights_cpu",
    "round_shift_rne",
    "save_drec_spec",
    "scale_lut_u8",
    "skip_threshold_int",
    "tensor_bytes_sha256",
    "wsilu_lut_q2_13",
]
