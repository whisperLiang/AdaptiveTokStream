"""Unit tests for canonical DREC CDFs, LUTs, and CPU weight quantization."""

from __future__ import annotations

import math

import numpy as np

from adaptivetokstream.drec.tables import (
    INT16_MAX,
    INT16_MIN,
    PROB_MAX,
    canonical_bit_estimator_cdf,
    canonical_gaussian_cdf,
    fold_dcb_bias_cpu,
    quantize_conv_weights_cpu,
    round_shift_rne,
    scale_lut_u8,
    skip_threshold_int,
    wsilu_lut_q2_13,
)


def test_canonical_gaussian_cdf_invariants() -> None:
    cdf, lengths = canonical_gaussian_cdf()
    assert cdf.shape == (128, 19)
    assert cdf.dtype == np.dtype("<i4")
    assert lengths.shape == (128,)
    for row_idx in range(128):
        length = int(lengths[row_idx])
        assert 5 <= length <= 19
        row = cdf[row_idx, :length]
        assert int(row[0]) == 0
        assert int(row[-1]) == PROB_MAX
        assert np.all(np.diff(row) >= 1)


def test_canonical_bit_estimator_cdf_invariants() -> None:
    rng = np.random.default_rng(272026)
    h = rng.normal(0.0, 0.05, size=(4, 8, 4)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(4, 8, 4)).astype(np.float32)
    a = rng.normal(0.0, 0.05, size=(4, 8, 3)).astype(np.float32)
    cdf, lengths = canonical_bit_estimator_cdf(h, b, a)
    assert cdf.shape == (32, 19)
    for row_idx in range(32):
        length = int(lengths[row_idx])
        row = cdf[row_idx, :length]
        assert int(row[0]) == 0
        assert int(row[-1]) == PROB_MAX
        assert np.all(np.diff(row) >= 1)


def test_wsilu_lut_q2_13_accuracy_and_bounds() -> None:
    lut = wsilu_lut_q2_13()
    assert lut.shape == (65536,)
    assert lut.dtype == np.dtype("<i2")
    assert int(lut[0]) == 0
    assert int(lut[32768]) == 0
    # At u = 1.0 -> idx = 32768 + 8192 = 40960
    expected = round(8192.0 / (1.0 + math.exp(-4.0)))
    assert abs(int(lut[32768 + 8192]) - expected) <= 1
    # At u = 3.9998779296875 -> virtually linear
    assert abs(int(lut[-1]) - 32767) <= 1


def test_scale_lut_u8_monotonic_and_endpoints() -> None:
    lut = scale_lut_u8(10)
    assert lut.shape == (65536,)
    assert lut.dtype == np.uint8
    # Negative scales map to 0
    assert int(lut[65535]) == 0
    assert int(lut[32768]) == 0
    # 0.11 * 1024 = 112.64 -> <= 112 maps to 0
    assert int(lut[112]) == 0
    # 16.0 * 1024 = 16384 -> maps to 127
    assert int(lut[16384]) == 127
    assert int(lut[32767]) == 127
    # Non-decreasing across non-negative int16 values
    assert np.all(np.diff(lut[:32768].astype(np.int32)) >= 0)
    assert skip_threshold_int(0.12, 10) == 123


def test_round_shift_rne_ties_to_even() -> None:
    vals = np.array([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    got = round_shift_rne(vals, 1)
    # -2.5 -> -2, -1.5 -> -2, -0.5 -> 0, 0.5 -> 0, 1.5 -> 2, 2.5 -> 2
    assert got.tolist() == [-2, -2, -2, -1, 0, 0, 0, 1, 2, 2, 2]


def test_quantize_conv_weights_multi_group_precision() -> None:
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.5, size=(16, 24, 1, 1)).astype(np.float32)
    b = rng.normal(0.0, 0.2, size=(16,)).astype(np.float32)
    w_i16, shifts, b_i64, b_ref = quantize_conv_weights_cpu(w, b, [(8, 7), (16, 10)])
    assert b_ref == 10
    assert w_i16.dtype == np.int16
    assert shifts.dtype == np.uint8
    assert b_i64.dtype == np.int64
    x_a = rng.uniform(-10.0, 10.0, size=(32, 8))
    x_b = rng.uniform(-2.0, 2.0, size=(32, 16))
    xa_q = np.clip(np.rint(x_a * (1 << 7)), INT16_MIN, INT16_MAX).astype(np.int64)
    xb_q = np.clip(np.rint(x_b * (1 << 10)), INT16_MIN, INT16_MAX).astype(np.int64)
    x_q = np.concatenate([xa_q, xb_q], axis=1)
    acc = x_q @ w_i16[:, :, 0, 0].astype(np.int64).T + b_i64[None, :]
    got = np.empty_like(acc, dtype=np.float64)
    for c in range(16):
        got[:, c] = acc[:, c] / float(1 << (b_ref + int(shifts[c])))
    ref = (xa_q / 128.0) @ w[:, :8, 0, 0].T + (xb_q / 1024.0) @ w[:, 8:, 0, 0].T + b[None, :]
    assert float(np.max(np.abs(got - ref))) < 3e-3
    assert float(np.mean(np.abs(got - ref))) < 5e-4


def test_fold_dcb_bias_cpu() -> None:
    b2 = np.array([1.0, -2.0], dtype=np.float32)
    w3 = np.array([[0.5, 0.25], [-1.0, 2.0]], dtype=np.float32)[:, :, None, None]
    b3 = np.array([0.1, -0.3], dtype=np.float32)
    folded = fold_dcb_bias_cpu(b2, w3, b3)
    assert np.allclose(folded, np.array([0.1, -5.3]), atol=1e-7)


def test_drec_spec_load_roundtrip_and_tamper(tmp_path) -> None:
    import json

    from adaptivetokstream.drec.spec import default_spec_path, load_drec_spec, save_drec_spec

    spec = load_drec_spec(default_spec_path())
    assert spec.version == "drec-v1"
    assert len(spec.models) >= 5
    out = tmp_path / "spec.json"
    digest = save_drec_spec(spec, out)
    reloaded = load_drec_spec(out)
    assert reloaded.spec_sha256 == digest

    raw = json.loads(out.read_text())
    raw["headroom_multiplier"] = 999.0
    out.write_text(json.dumps(raw))
    tampered = load_drec_spec(out)
    assert tampered.spec_sha256 != digest


def test_drec_packer_cpu_primitives() -> None:
    from adaptivetokstream.drec.packer import (
        _pack_conv1x1,
        _pack_d3x3,
        _pack_dcb,
        _pack_dcb_chain,
        _pack_subpel,
        _pack_video_quant_and_prefix,
    )
    from adaptivetokstream.drec.spec import DrecModelSpec

    rng = np.random.default_rng(42)
    spec = DrecModelSpec("test", "0" * 64, "0" * 64, "0" * 64, {}, {})
    tensors: dict[str, np.ndarray] = {}
    ints: dict[str, int] = {}

    w = rng.normal(0.0, 0.1, size=(16, 16, 1, 1)).astype(np.float32)
    b = rng.normal(0.0, 0.05, size=(16,)).astype(np.float32)
    _pack_conv1x1(tensors, ints, "c.", w, b, [(16, 10)], [(16, 10)], has_wsilu=True)
    assert "c.w_hi" in tensors and "c.w_lo" in tensors and "c.shift_q13" in tensors

    dw = rng.normal(0.0, 0.1, size=(16, 1, 3, 3)).astype(np.float32)
    _pack_d3x3(tensors, ints, "d.", dw, 10, 10)
    assert tensors["d.w_i16"].shape == (9, 16)

    def _dcb_sd(prefix: str, cin: int, cout: int) -> dict[str, np.ndarray]:
        d = {
            f"{prefix}dc.0.weight": rng.normal(0, 0.1, (cout, cout, 1, 1)).astype(np.float32),
            f"{prefix}dc.0.bias": np.zeros(cout, np.float32),
            f"{prefix}dc.2.weight": rng.normal(0, 0.1, (cout, 1, 3, 3)).astype(np.float32),
            f"{prefix}dc.2.bias": np.zeros(cout, np.float32),
            f"{prefix}dc.3.weight": rng.normal(0, 0.1, (cout, cout, 1, 1)).astype(np.float32),
            f"{prefix}dc.3.bias": np.zeros(cout, np.float32),
            f"{prefix}ffn.0.weight": rng.normal(0, 0.1, (cout * 4, cout, 1, 1)).astype(np.float32),
            f"{prefix}ffn.0.bias": np.zeros(cout * 4, np.float32),
            f"{prefix}ffn.2.weight": rng.normal(0, 0.1, (cout, cout, 1, 1)).astype(np.float32),
            f"{prefix}ffn.2.bias": np.zeros(cout, np.float32),
        }
        if cin != cout:
            d[f"{prefix}adaptor.weight"] = rng.normal(0, 0.1, (cout, cin, 1, 1)).astype(np.float32)
            d[f"{prefix}adaptor.bias"] = np.zeros(cout, np.float32)
        return d

    sd = {**_dcb_sd("blk.0.", 8, 16), **_dcb_sd("blk.1.", 16, 16)}
    sd["sub.conv.0.weight"] = rng.normal(0, 0.1, (64, 16, 1, 1)).astype(np.float32)
    sd["q_decoder"] = np.ones((4, 16), np.float32)
    sd["q_feature"] = np.ones((4, 16), np.float32)
    sd["pht_prefix_bias"] = np.zeros((4, 16, 16), np.float32)
    sd["pht_prefix_scale"] = np.ones((4, 16, 16), np.float32)

    assert _pack_dcb(sd, spec, tensors, ints, "blk.0.", [(8, 10)], 10) == 10
    assert _pack_dcb_chain(sd, spec, tensors, ints, "blk.", 2, [(8, 10)], 16, 10) == 10
    assert _pack_subpel(sd, spec, tensors, ints, "sub.", 10) == 10
    _pack_video_quant_and_prefix(sd, tensors, 14, 14, 7)
    assert "pht_prefix_scale_i16" in tensors


def test_playback_lazy_render_policy() -> None:
    from fractions import Fraction

    from adaptivetokstream.backends.contracts import (
        CodecCapabilities,
        CodecIdentity,
        PrefixPoint,
        ReferenceDependency,
        UnitDescriptor,
    )
    from adaptivetokstream.buffer import ProgressiveReceiver
    from adaptivetokstream.playback import Playback
    from adaptivetokstream.protocol import Hello

    class _DummyDecoder:
        def decode_fragment(self, *_a, **_kw):  # pragma: no cover
            raise AssertionError("not called")

        def retire(self, _uid: int) -> None:
            pass

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    ident = CodecIdentity("pht_ld", "a3-drec", "0" * 40, ("0" * 64,), "cfg")
    caps = CodecCapabilities(1, 8, 5, (32,), incremental_entropy_decode=True)
    hello = Hello(1, ident, caps, 16, 16, Fraction(30, 1), (0, 33333), "vod", 500)
    rx = ProgressiveReceiver(_DummyDecoder(), ident, caps)
    pb = Playback(hello, rx, lazy_render_lead_s=0.06)
    intra = UnitDescriptor(0, (0,), (0,), 16, 16, ident, (PrefixPoint(1, 10, 0),), 32, 0, 1, True, None)
    pb.begin_unit(intra)
    prefixes = tuple(PrefixPoint(s, s * 10, 0) for s in range(1, 9))
    desc = UnitDescriptor(
        1, (1,), (33333,), 16, 16, ident, prefixes, 32, 0, 5, False, ReferenceDependency(0, 0),
    )
    pb.begin_unit(desc)
    st = rx.states[1]
    assert pb._should_render(st, 3, now=0.0) is None
    assert pb._should_render(st, 5, now=0.0) is False
    assert pb._should_render(st, 8, now=0.0) is True
    assert pb._should_render(st, 5, now=0.50) is True
