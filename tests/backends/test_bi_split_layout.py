"""Unit tests for P2 BI-Split-L8 (band_interleaved=2) layout and active-SHA spec lookup."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sumi.backends import pht_tok as pht_mod
from sumi.backends.contracts import CodecCapabilities


class _FakeTensor:
    """Minimal NumPy-backed tensor shim for testing layout partitioning without PyTorch."""

    def __init__(self, arr: np.ndarray) -> None:
        self.arr = np.asarray(arr)

    def to(self, device=None, dtype=None):
        if dtype is None:
            return self
        return _FakeTensor(self.arr.astype(dtype))

    def view(self, *shape: int) -> _FakeTensor:
        return _FakeTensor(self.arr.reshape(shape))

    def contiguous(self, memory_format=None) -> _FakeTensor:
        return _FakeTensor(np.ascontiguousarray(self.arr))

    def __mod__(self, other: int) -> _FakeTensor:
        return _FakeTensor(self.arr % other)

    def __lt__(self, other: int) -> _FakeTensor:
        return _FakeTensor(self.arr < other)

    def __ge__(self, other: int) -> _FakeTensor:
        return _FakeTensor(self.arr >= other)

    def __and__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.arr & other.arr)

    def __add__(self, other: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(self.arr + other.arr)


class _FakeTorch:
    int64 = np.int64
    float16 = np.float16
    channels_last = "channels_last"

    @staticmethod
    def from_numpy(arr: np.ndarray) -> _FakeTensor:
        return _FakeTensor(arr.copy())

    @staticmethod
    def arange(n: int, device=None) -> _FakeTensor:
        return _FakeTensor(np.arange(n, dtype=np.int64))

    @staticmethod
    def zeros_like(t: _FakeTensor, dtype=None) -> _FakeTensor:
        return _FakeTensor(np.zeros_like(t.arr, dtype=dtype or t.arr.dtype))


def test_bi_split_l8_layout_disjoint_8_stage_partition_and_spatial_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channels, h, w = 128, 4, 4
    n_elems = channels * h * w
    # Checkerboard masks in NCHW (1, C, H, W) matching DREC 2x spatial checkerboard
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    m_even = ((yy + xx) % 2) == 0
    m_odd = ~m_even
    m0 = np.zeros((1, channels, h, w), dtype=bool)
    m0[0, : channels // 2] = m_even[None, :, :]
    m0[0, channels // 2 :] = m_odd[None, :, :]
    m1 = ~m0

    # Channels-last flat indices: idx = (y * W + x) * C + c
    flat_idx = np.arange(n_elems, dtype=np.int64)
    ch = flat_idx % channels
    pos = flat_idx // channels
    y_coord = pos // w
    x_coord = pos % w
    is_m0 = m0[0, ch, y_coord, x_coord]
    band = (ch % 64) // 16

    # Upstream flat_order(8) groups: 0..3 = M0 bands 0..3, 4..7 = M1 bands 0..3
    groups = [flat_idx[is_m0 & (band == b)] for b in range(4)] + [
        flat_idx[(~is_m0) & (band == b)] for b in range(4)
    ]
    base_order = np.concatenate(groups)
    base_bounds = np.array([0, *np.cumsum([len(g) for g in groups])], dtype=np.int64)

    class FakeLayout:
        def __init__(self, _adapter) -> None:
            self.device = SimpleNamespace(type="cpu")
            self.channels = channels
            self.masks = (_FakeTensor(m0), _FakeTensor(m1))
            self.dense_gpu = SimpleNamespace(zero_=lambda: None)
            self._layer_orders: dict = {}
            self._spatial_masks: dict = {}
            self.plan = SimpleNamespace(flat_order=lambda layers: (base_order, base_bounds))

    monkeypatch.setattr(
        pht_mod,
        "upstream_import",
        lambda name: SimpleNamespace(
            Layout=FakeLayout,
            ReferenceKey=lambda *args: args,
        ),
    )

    peer = SimpleNamespace(adapter=SimpleNamespace(initialize=lambda _r: None), key=None, layout=None)
    pht_mod._attach_layout_cache(peer, {}, band_interleaved=2, is_encoder=True, torch_mod=_FakeTorch)
    hdr = SimpleNamespace(chunk_id=0, reference_version=1, height=64, width=64)
    peer.install(hdr, None)

    order_t, bounds_t = peer.layout.layer_order(8)
    order = order_t.arr
    bounds = bounds_t.arr
    assert len(bounds) == 9
    assert int(bounds[0]) == 0 and int(bounds[-1]) == n_elems
    assert np.array_equal(np.sort(order), flat_idx)

    # Verify exact semantic contents of every BI-Split-L8 stage S1..S8
    expected_stage_preds = [
        lambda idx: is_m0[idx] & ((ch[idx] % 64) < 8),                         # S1: M0 B0a
        lambda idx: (~is_m0[idx]) & ((ch[idx] % 64) < 8),                      # S2: M1 B0a (r=2)
        lambda idx: is_m0[idx] & ((ch[idx] % 64) >= 8) & ((ch[idx] % 64) < 16),  # S3: M0 B0b
        lambda idx: (~is_m0[idx]) & ((ch[idx] % 64) >= 8) & ((ch[idx] % 64) < 16),  # S4: M1 B0b (r=4)
        lambda idx: is_m0[idx] & ((ch[idx] % 64) >= 16) & ((ch[idx] % 64) < 32),  # S5: M0 B1
        lambda idx: (~is_m0[idx]) & ((ch[idx] % 64) >= 16) & ((ch[idx] % 64) < 32),  # S6: M1 B1
        lambda idx: is_m0[idx] & ((ch[idx] % 64) >= 32),                       # S7: M0 B2+B3
        lambda idx: (~is_m0[idx]) & ((ch[idx] % 64) >= 32),                    # S8: M1 B2+B3
    ]
    for st, pred in enumerate(expected_stage_preds):
        sl = order[int(bounds[st]) : int(bounds[st + 1])]
        assert len(sl) > 0
        assert bool(np.all(pred(sl)))

    # Verify spatial_mask(8, k_ref) matches cumulative mask exactly for r=2, r=4, r=8
    ch64_grid = (np.arange(channels)[None, :, None, None] % 64)
    r2_mask = peer.layout.spatial_mask(8, 2).arr
    assert np.array_equal(r2_mask, np.broadcast_to(ch64_grid < 8, m0.shape).astype(np.float16))
    r4_mask = peer.layout.spatial_mask(8, 4).arr
    assert np.array_equal(r4_mask, np.broadcast_to(ch64_grid < 16, m0.shape).astype(np.float16))
    r8_mask = peer.layout.spatial_mask(8, 8).arr
    assert np.array_equal(r8_mask, np.ones_like(m0, dtype=np.float16))


@pytest.mark.parametrize(
    ("active_sha", "expected_bi", "expected_cr"),
    [
        ("09" * 32, 2, -1),  # BI-Split-L8 sorts BEFORE base LD ("26"*32)
        ("2b" * 32, 1, 6),   # BI-CR-v3 sorts AFTER base LD ("26"*32)
    ],
)
def test_pht_tok_drec_spec_selects_active_ld_sha_regardless_of_key_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    active_sha: str,
    expected_bi: int,
    expected_cr: int,
) -> None:
    img_sha = "aa" * 32
    base_ld_sha = "26" * 32
    for name in ("cvpr2026_image.pth.tar", "pht_tok_ld.pth.tar"):
        (tmp_path / name).write_bytes(b"stub")

    manifest = {
        "schema_version": 1,
        "method": "PHT-Tok",
        "sealed": False,
        "files": {
            "image": {"filename": "cvpr2026_image.pth.tar", "sha256": img_sha},
            "ld": {"filename": "pht_tok_ld.pth.tar", "sha256": active_sha},
            "hts": {"filename": "pht_tok_hts.pth.tar", "sha256": None},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "drec_spec_v1.json").write_text("{}")

    models_unsorted = {
        base_ld_sha: SimpleNamespace(kind="dmc_ld", activation_bits={}),
        active_sha: SimpleNamespace(
            kind="dmc_ld",
            activation_bits=(
                {"band_interleaved": expected_bi}
                if expected_cr < 0
                else {"band_interleaved": expected_bi, "coarse_refine_kfine": expected_cr}
            ),
        ),
    }
    # Sort keys alphabetically just like json.dumps(..., sort_keys=True)
    spec = SimpleNamespace(
        spec_sha256="f" * 64,
        models={k: models_unsorted[k] for k in sorted(models_unsorted)},
    )

    def validate_entry(entry: dict, role: str, filename: str, *, digest_required: bool) -> None:
        assert entry.get("filename") == filename
        d = entry.get("sha256")
        if d is None and not digest_required:
            return
        assert isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d)

    config_pkg = SimpleNamespace(
        CHECKPOINT_FILENAMES={
            "image": "cvpr2026_image.pth.tar",
            "ld": "pht_tok_ld.pth.tar",
            "hts": "pht_tok_hts.pth.tar",
        },
        RESET_INTERVAL=128,
        SKIP_THRESHOLD=0.15,
        _validate_entry=validate_entry,
        load_manifest=dict,
    )
    drec_spec_pkg = SimpleNamespace(load_drec_spec=lambda path=None: spec)
    packer_pkg = SimpleNamespace(pack_dmc_ld_drec=lambda sd, s, st, dev: ({}, {}))

    class FakeEndpoint:
        def __init__(self, **_kwargs) -> None:
            self.mode = SimpleNamespace(layers=8)
            self.weights = tmp_path
            self.weight_hashes = (img_sha, active_sha)
            self.model_id = b"12345678"
            self.drec_spec = spec

    from sumi.backends import predictive as pred_mod

    def _fake_init(self, _f, _d) -> None:
        self.torch = SimpleNamespace()
        self.device = "cuda"

    monkeypatch.setattr(pred_mod.PredictiveRuntime, "__init__", _fake_init)
    monkeypatch.setattr(
        pht_mod,
        "upstream_import",
        lambda name: {
            "pht_tok.api": SimpleNamespace(PHTTok=FakeEndpoint),
            "pht_tok.config": config_pkg,
            "pht_tok.bitstream": SimpleNamespace(),
            "pht_tok.drec.spec": drec_spec_pkg,
            "pht_tok.drec.packer": packer_pkg,
            "third_party.DCVC.src.utils.transforms": SimpleNamespace(),
            "pht_tok.native.adapter": SimpleNamespace(centered_yuv=lambda *a: None),
        }[name],
    )

    backend = pht_mod.PHTTokBackend(
        "pht_ld", "drec", CodecCapabilities(1, 8, reference_stage=8), tmp_path, "cuda"
    )
    assert backend.band_interleaved == expected_bi
    assert backend.coarse_refine_kfine == expected_cr
