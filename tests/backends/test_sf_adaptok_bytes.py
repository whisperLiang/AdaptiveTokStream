"""Unit tests for SFT1 byte-prefix serialization, slice maps, and stateful re-decoding."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adaptivetokstream.backends import sf_adaptok as sf_mod
from adaptivetokstream.backends.contracts import CodecCapabilities, FrameBatch
from adaptivetokstream.backends.sf_adaptok import (
    MAX_SLICES,
    SLICE_TOKENS,
    TIER_SLICES,
    TIER_TOKENS,
    SFAdapTokBackend,
    deserialize_sf_layers,
    pack_u6,
    serialize_sf_layers,
    unpack_u6,
)
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.media import FrameAssembler, PreparedVideo
from adaptivetokstream.protocol import Hello, read_hello, write_hello


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 5, 17, 135])
def test_u6_packer_roundtrip_and_canonical_padding(count: int) -> None:
    rng = np.random.default_rng(100 + count)
    vals = rng.integers(0, 48, count, dtype=np.uint8)
    packed = pack_u6(vals)
    assert len(packed) == (count * 6 + 7) // 8
    np.testing.assert_array_equal(unpack_u6(packed, count), vals)
    pad_bits = (-count * 6) % 8
    if pad_bits and packed:
        bad = bytearray(packed)
        bad[-1] |= 1
        with pytest.raises(ValueError, match="padding"):
            unpack_u6(bytes(bad), count)


@pytest.mark.parametrize("bad_vals", [np.array([-1]), np.array([64])])
def test_u6_rejects_out_of_range(bad_vals: np.ndarray) -> None:
    with pytest.raises(ValueError):
        pack_u6(bad_vals)
    with pytest.raises(ValueError):
        unpack_u6(b"\x00", 2)


def _monotonic_schedule(windows: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    schedule = np.zeros((len(TIER_SLICES), windows), dtype=np.int64)
    schedule[0] = 1
    schedule[-1] = MAX_SLICES
    prev = schedule[0].copy()
    for idx in range(1, len(TIER_SLICES) - 1):
        target = TIER_SLICES[idx] * windows
        curr = prev.copy()
        rem = target - int(curr.sum())
        while rem > 0:
            win = int(rng.integers(0, windows))
            if curr[win] < MAX_SLICES:
                curr[win] += 1
                rem -= 1
        schedule[idx] = curr
        prev = curr
    return schedule


def test_sft1_uniform_and_adaptive_prefixes_roundtrip_and_detect_corruption() -> None:
    windows = 135
    rng = np.random.default_rng(2026)
    tokens = rng.integers(0, 8192, (windows, 768), dtype=np.uint16)
    schedule = _monotonic_schedule(windows)

    for adaptive, sched in ((False, None), (True, schedule)):
        payload, points = serialize_sf_layers(
            tokens, 1920, 1080, 4, adaptive=adaptive, slices_by_stage=sched, intra=True,
        )
        assert len(points) == 7 and points[-1].end_offset == len(payload)
        assert points[0].end_offset == sf_mod._HEADER.size + sf_mod._LAYER.size + (2160 * 13 + 7) // 8
        for stage, point in enumerate(points, 1):
            rec_toks, rec_slices = deserialize_sf_layers(
                payload[:point.end_offset], points[:stage], windows, 1920, 1080, 4,
                adaptive=adaptive, intra=True,
            )
            expected_slices = (
                np.full(windows, TIER_SLICES[stage - 1], dtype=np.int64)
                if not adaptive else schedule[stage - 1]
            )
            np.testing.assert_array_equal(rec_slices, expected_slices)
            for m in range(windows):
                cnt = int(expected_slices[m]) * SLICE_TOKENS
                np.testing.assert_array_equal(rec_toks[m, :cnt], tokens[m, :cnt])
                assert not np.any(rec_toks[m, cnt:])

        for cut in (points[0].end_offset, points[2].end_offset, len(payload)):
            stage = next(p.stage for p in points if p.end_offset == cut)
            for flip in (0, 15, cut - 1):
                corrupted = bytearray(payload[:cut])
                corrupted[flip] ^= 1
                with pytest.raises(ValueError):
                    deserialize_sf_layers(
                        bytes(corrupted), points[:stage], windows, 1920, 1080, 4,
                        adaptive=adaptive, intra=True,
                    )


def test_sft1_rejects_invalid_schedules_and_mismatched_flags() -> None:
    windows = 4
    tokens = np.zeros((windows, 768), dtype=np.uint16)
    good = _monotonic_schedule(windows)
    bad_base = good.copy()
    bad_base[0, 0] = 2
    bad_base[0, 1] = 0
    bad_mono = good.copy()
    bad_mono[2, 0] += 1
    bad_mono[2, 1] -= 1
    if bad_mono[2, 1] >= bad_mono[1, 1]:
        bad_mono[2, 1] = bad_mono[1, 1] - 1
        bad_mono[2, 0] = TIER_SLICES[2] * windows - int(bad_mono[2, 1:].sum())
    bad_sum = good.copy()
    bad_sum[3, 0] -= 1
    for invalid in (bad_base, bad_mono, bad_sum, good[:-1]):
        with pytest.raises(ValueError):
            serialize_sf_layers(tokens, 256, 256, 4, adaptive=True, slices_by_stage=invalid)
    payload, points = serialize_sf_layers(tokens, 256, 256, 4, adaptive=False, intra=True)
    with pytest.raises(ValueError):
        deserialize_sf_layers(payload, points, windows, 256, 256, 4, adaptive=False, intra=False)
    with pytest.raises(ValueError):
        deserialize_sf_layers(
            payload, (*points[:-1], replace(points[-1], end_offset=len(payload) - 1)),
            windows, 256, 256, 4,
        )


def test_multiframe_progressive_intra_hello_and_gop_alignment() -> None:
    caps = SFAdapTokBackend.capabilities
    assert caps.effective_gop(129) == 128
    assert caps.effective_gop(0) == 0
    assert CodecCapabilities(8, 16, 8).effective_gop(129) == 129
    rgb = np.zeros((10, 3, 16, 16), dtype=np.uint8)
    pts = tuple(i * 33_333 for i in range(10))
    video = PreparedVideo(Path("."), rgb, pts, Fraction(30), {"frames_sha256": "0" * 64})
    with pytest.raises(ValueError):
        FrameAssembler(video, caps, 129)
    asm = FrameAssembler(video, caps, 8)
    plan = []
    while item := asm.take(10):
        batch, intra = item
        plan.append((batch.frame_ids, intra))
    assert plan == [((0, 1, 2, 3), True), ((4, 5, 6, 7), False), ((8, 9), True)]

    codec = sf_mod.CodecIdentity("sf_adaptok", "adaptive", "1" * 40, ("2" * 64,), "sft1")
    hello = Hello(1, codec, caps, 1920, 1080, Fraction(30), pts, "live", 500)
    assert read_hello(write_hello(hello)[5:]) == hello


def _install_fake_sf(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    torch = pytest.importorskip("torch")
    ckpt = tmp_path / "sf-adaptok.pt"
    ckpt.write_bytes(b"weights")
    cfg_file = tmp_path / "configs/sf_adaptok_1080p.yaml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text("tile_pixels: 128\n")

    class FakeState:
        def __init__(self, base_ref=None):
            self.base_ref = base_ref

    class FakePacket:
        def __init__(self, codes, output_size, frames, window_slices=None):
            self.codes = codes
            self.output_size = output_size
            self.frames = frames
            self.window_slices = window_slices

    class FakeConfig:
        temporal_patch_size = 4
        slice_tokens = SLICE_TOKENS
        codebook_size = 8192
        tier_tokens_per_window = TIER_TOKENS
        max_tokens_per_window = 768
        f8_window_size = 16

        @staticmethod
        def from_yaml(_path):
            return FakeConfig()

        @staticmethod
        def window_grid(size):
            return (-(-size[0] // 128), -(-size[1] // 128))

        @classmethod
        def num_windows(cls, size):
            gh, gw = cls.window_grid(size)
            return gh * gw

    class FakeModel:
        def __init__(self):
            self.stem = SimpleNamespace(
                down4=SimpleNamespace(project=SimpleNamespace(weight=torch.zeros(1, dtype=torch.float32)))
            )
            self.foundation = SimpleNamespace(
                bottleneck=SimpleNamespace(dequantize=lambda c: c.float().unsqueeze(-1))
            )

        def load_state_dict(self, _sd, strict=True):
            return None

        def to(self, **_kwargs):
            return self

        def eval(self):
            return self

        def temporal_prior(self, base_ref, _shape, dtype):
            return None if base_ref is None else base_ref.to(dtype)

        def _locked_next_ref(self, vals_base, _b, gh, gw, prior_f8, _prev):
            prior_val = 0.0 if prior_f8 is None else float(prior_f8.mean().item())
            val = float(vals_base[:, :SLICE_TOKENS].float().mean().item()) + 0.25 * prior_val
            return torch.full((1, 4, gh, gw), val, dtype=torch.float32)

        def scorer(self, pre_all, _vq_all, _err):
            bm = pre_all.size(0)
            return torch.linspace(2.0, 0.2, MAX_SLICES - 1).unsqueeze(0).expand(bm, -1)

        def _encode_windows(self, x, state, _needed, alpha=1.0, diagnostics=False,
                            need_scorer_inputs=False):
            size = (x.size(-2), x.size(-1))
            gh, gw = FakeConfig.window_grid(size)
            m = gh * gw
            seed = round(float(x.mean().item()) * 1000) + 1
            codes = (torch.arange(m * 768, dtype=torch.int32).reshape(m, 768) + seed) % 8192
            prior = self.temporal_prior(state.base_ref, (gh * 16, gw * 16), torch.float32)
            vals = codes.float().unsqueeze(-1)
            next_ref = self._locked_next_ref(vals[:, :SLICE_TOKENS], 1, gh, gw, prior, state.base_ref)
            pair = (torch.ones((m, 768, 4)), torch.ones((m, 768, 4))) if need_scorer_inputs else None
            return vals, None, codes, prior, FakeState(next_ref), torch.tensor(0.0), (), pair, None

        def decode_block(self, pkt, cache=None):
            state = cache or FakeState()
            h, w = pkt.output_size
            gh, gw = FakeConfig.window_grid(pkt.output_size)
            m = gh * gw
            if pkt.window_slices is None:
                n = pkt.codes.size(1)
                s = n // (m * SLICE_TOKENS)
                win_codes = pkt.codes.reshape(1, s, m, SLICE_TOKENS).permute(0, 2, 1, 3).reshape(m, s * SLICE_TOKENS)
            else:
                counts = pkt.window_slices[0] * SLICE_TOKENS
                k_pad = int(counts.max().item())
                win_codes = torch.zeros((m, k_pad), dtype=torch.int32)
                cur = 0
                for idx in range(m):
                    c = int(counts[idx].item())
                    win_codes[idx, :c] = pkt.codes[0, cur : cur + c]
                    cur += c
            prior = self.temporal_prior(state.base_ref, (gh * 16, gw * 16), torch.float32)
            vals = self.foundation.bottleneck.dequantize(win_codes[:, :SLICE_TOKENS])
            next_ref = self._locked_next_ref(vals, 1, gh, gw, prior, state.base_ref)
            level = float(pkt.codes.float().mean().item()) / 8192.0
            prior_term = 0.0 if prior is None else float(prior.mean().item()) * 1e-4
            val = min(1.0, max(0.0, level + prior_term))
            rec = torch.full((1, 3, pkt.frames, h, w), val, dtype=torch.float32)
            return SimpleNamespace(reconstruction=rec, cache=FakeState(next_ref))

    def fake_interleave(win_tensor, batch, windows, slice_tokens):
        s = win_tensor.size(1) // slice_tokens
        return win_tensor.reshape(batch, windows, s, slice_tokens).permute(0, 2, 1, 3).reshape(batch, -1)

    def fake_pack_adaptive(win_codes, window_slices, slice_tokens):
        counts = window_slices[0] * slice_tokens
        pieces = [win_codes[0, m, :int(counts[m].item())] for m in range(win_codes.size(1))]
        return torch.cat(pieces, dim=0).unsqueeze(0)

    def fake_alloc(_gains, total_tokens, *, num_windows, slice_tokens, max_slices, tier_slices=None):
        extra = total_tokens // slice_tokens - num_windows
        counts = torch.ones((1, num_windows), dtype=torch.int64)
        for m in range(num_windows):
            take = min(max_slices - 1, extra)
            counts[0, m] += take
            extra -= take
        return counts

    sf_pkg = SimpleNamespace(
        SFAdapTokConfig=FakeConfig,
        SFAdapTok=lambda _cfg, load_pretrained=False: FakeModel(),
        StreamState=FakeState,
        TokenPacket=FakePacket,
    )
    tokens_pkg = SimpleNamespace(
        _interleave_slices=fake_interleave,
        _pack_adaptive_codes=fake_pack_adaptive,
    )
    alloc_pkg = SimpleNamespace(allocate_window_slices=fake_alloc)

    monkeypatch.setattr(sf_mod, "activate", lambda _family: tmp_path)
    monkeypatch.setattr(sf_mod, "verify_hash", lambda _p, _e: "a" * 64)
    monkeypatch.setattr(
        sf_mod,
        "upstream_import",
        lambda name: {"sf_adaptok": sf_pkg, "sf_adaptok.tokens": tokens_pkg,
                      "sf_adaptok.allocation": alloc_pkg}[name],
    )
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: {})
    return ckpt


@pytest.mark.parametrize("variant", ["adaptive", "uniform"])
def test_sf_adaptok_redecode_reference_stability_and_intra_recovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: str,
) -> None:
    ckpt = _install_fake_sf(monkeypatch, tmp_path)
    backend = SFAdapTokBackend(variant, ckpt, "cpu")
    tx = backend.create_encoder()
    rx_inc = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    rx_direct = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)

    rgb = np.arange(9, dtype=np.uint8)[:, None, None, None] + np.zeros((9, 3, 128, 256), np.uint8)
    pts = tuple(i * 33_333 for i in range(9))

    b0 = FrameBatch(rgb[0:4], (0, 1, 2, 3), pts[0:4])
    b1 = FrameBatch(rgb[4:8], (4, 5, 6, 7), pts[4:8])
    b2 = FrameBatch(rgb[8:9], (8,), pts[8:9])

    u0 = tx.encode(b0)
    u1 = tx.encode(b1)
    u2 = tx.encode(b2, force_intra=True)
    assert u0.descriptor.is_intra and not u1.descriptor.is_intra and u2.descriptor.is_intra
    assert u2.descriptor.reference_version == 1

    # Multi-stage progressive re-decode (Stage 1 -> 4 -> 7) must match direct Stage 7 and encoder ref
    rx_inc.begin_unit(u0.descriptor)
    rx_inc.append_bytes(u0.descriptor.unit_id, 0, u0.payload)
    for st in (1, 4, 7):
        res_inc = rx_inc.decode(u0.descriptor.unit_id, st)
    rx_direct.begin_unit(u0.descriptor)
    rx_direct.append_bytes(u0.descriptor.unit_id, 0, u0.payload)
    res_dir = rx_direct.decode(u0.descriptor.unit_id, 7)
    np.testing.assert_allclose(res_inc.frames.numpy(), res_dir.frames.numpy(), rtol=0, atol=0)
    rx_inc.retire(u0.descriptor.unit_id)
    rx_direct.retire(u0.descriptor.unit_id)

    # Render=False late reference commit on u1 must match encoder digest after u1
    rx_inc.begin_unit(u1.descriptor)
    rx_inc.freeze(u1.descriptor.unit_id, 0)
    rx_inc.append_bytes(u1.descriptor.unit_id, 0, u1.prefix(1))
    job = rx_inc.prepare_decode(u1.descriptor.unit_id, 1, render=False)
    out = job.run(rx_inc.decoder)
    assert out.frames is None and out.reference_committed
    rx_inc.finish_decode(job, out)
    rx_inc.retire(u1.descriptor.unit_id)

    # Intra recovery on tail chunk u2
    rx_inc.begin_unit(u2.descriptor)
    rx_inc.append_bytes(u2.descriptor.unit_id, 0, u2.prefix(3))
    tail = rx_inc.decode(u2.descriptor.unit_id, 3)
    assert tail.frames.shape == (1, 3, 128, 256)
    assert rx_inc.decoder.reference_digest() == tx.reference_digest()  # type: ignore[attr-defined]
    tx.close()
    rx_inc.close()
    rx_direct.close()


def test_sf_decode_session_incremental_parsing_state_reuse_and_stage_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    ckpt = _install_fake_sf(monkeypatch, tmp_path)
    backend = SFAdapTokBackend("adaptive", ckpt, "cpu")
    tx = backend.create_encoder()
    dec = backend.create_decoder()
    rgb = np.arange(8, dtype=np.uint8)[:, None, None, None] + np.zeros((8, 3, 128, 256), np.uint8)
    pts = tuple(i * 33_333 for i in range(8))

    # Full 7-stage unit: commit_only(S1) -> render(S4) -> incremental delta(S7)
    u0 = tx.encode(FrameBatch(rgb[0:4], (0, 1, 2, 3), pts[0:4]))
    d0 = u0.descriptor
    r1 = dec.decode_fragment(d0, 0, u0.prefix(1), 1, render=False)
    assert r1.frames is None and r1.reference_committed
    assert dec.last_parsed_layers == 1 and not dec.last_reused_reference

    # Calling render=True at S4 with offset=0 must parse only layers 2..4 and reuse Base-Anchor
    r4 = dec.decode_fragment(d0, 0, u0.prefix(4), 4, render=True)
    assert r4.frames is not None and r4.reference_committed
    assert dec.last_parsed_layers == 3 and dec.last_reused_reference

    # Calling render=True at S7 with incremental delta offset=end(4) must parse only layers 5..7
    off4 = d0.end_offset(4)
    r7 = dec.decode_fragment(d0, off4, u0.payload[off4:], 7, render=True)
    assert r7.frames is not None and dec.last_parsed_layers == 3 and dec.last_reused_reference

    dec.retire(d0.unit_id)
    assert d0.unit_id not in dec._sessions  # type: ignore[attr-defined]

    # Stage-capped encoding (max_stage=5) must produce valid 5-tier SFT1 accepted by check_unit
    u1_cap = tx.encode(FrameBatch(rgb[4:8], (4, 5, 6, 7), pts[4:8]), max_stage=5)
    assert u1_cap.descriptor.full_stage == 5
    backend.capabilities.check_unit(u1_cap.descriptor)
    r5 = dec.decode_fragment(u1_cap.descriptor, 0, u1_cap.payload, 5, render=True)
    assert r5.frames is not None and dec.reference_digest() == tx.reference_digest()
    tx.close()
    dec.close()


def test_sf_12tier_anchor_preserving_nested_roundtrip_and_stage_a_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    ckpt = _install_fake_sf(monkeypatch, tmp_path)
    # Verify anchor-preserving nested schedule locks all 7 anchor budgets identically
    b7 = SFAdapTokBackend("adaptive", ckpt, "cpu", layers=7)
    b12 = SFAdapTokBackend("adaptive", ckpt, "cpu", layers=12)
    assert b12.capabilities.layers == 12 and b12.stage_a_max_stage == 8
    tx7, tx12 = b7.create_encoder(), b12.create_encoder()
    dec12 = b12.create_decoder()

    rgb = np.arange(8, dtype=np.uint8)[:, None, None, None] + np.zeros((8, 3, 128, 256), np.uint8)
    pts = tuple(i * 33_333 for i in range(8))
    u7 = tx7.encode(FrameBatch(rgb[0:4], (0, 1, 2, 3), pts[0:4]))
    u12 = tx12.encode(FrameBatch(rgb[0:4], (0, 1, 2, 3), pts[0:4]))
    assert u12.descriptor.full_stage == 12
    assert tx12.reference_digest() == tx7.reference_digest()

    # Check every one of the 7 original anchors inside the 12-tier stream matches 7-tier slices exactly
    anchor_map = {sf_mod.FINE_TIER_TOKENS.index(t) + 1: i + 1 for i, t in enumerate(TIER_TOKENS)}
    for st12, st7 in anchor_map.items():
        tok7, sl7 = deserialize_sf_layers(
            u7.prefix(st7), u7.descriptor.prefixes[:st7], 2, 256, 128, 4,
            adaptive=True, intra=True, total_tiers=7, tier_slices=TIER_SLICES,
        )
        tok12, sl12 = deserialize_sf_layers(
            u12.prefix(st12), u12.descriptor.prefixes[:st12], 2, 256, 128, 4,
            adaptive=True, intra=True, total_tiers=12, tier_slices=sf_mod.FINE_TIER_SLICES,
        )
        np.testing.assert_array_equal(sl12, sl7)
        np.testing.assert_array_equal(tok12, tok7)

    # Incremental decode on 12-tier stream: commit S1 -> render S7 (192 tok) -> render S12 (768 tok)
    dec12.decode_fragment(u12.descriptor, 0, u12.prefix(1), 1, render=False)
    r7 = dec12.decode_fragment(u12.descriptor, 0, u12.prefix(7), 7, render=True)
    assert r7.frames is not None and dec12.last_reused_reference
    r12 = dec12.decode_fragment(u12.descriptor, 0, u12.payload, 12, render=True)
    assert r12.frames is not None and dec12.reference_digest() == tx12.reference_digest()
    dec12.retire(u12.descriptor.unit_id)

    # Live Stage-A capped 8-tier encoding (max_stage=8 -> 16..256 tok)
    u12_cap = tx12.encode(FrameBatch(rgb[4:8], (4, 5, 6, 7), pts[4:8]), max_stage=8)
    assert u12_cap.descriptor.full_stage == 8
    b12.capabilities.check_unit(u12_cap.descriptor)
    r8 = dec12.decode_fragment(u12_cap.descriptor, 0, u12_cap.payload, 8, render=True)
    assert r8.frames is not None and dec12.reference_digest() == tx12.reference_digest()
    tx7.close()
    tx12.close()
    dec12.close()
