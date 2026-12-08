"""Tests for loading custom unsealed SF-AdapTok and PHT-Tok checkpoints safely."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from adaptivetokstream.backends import pht_tok as pht_mod
from adaptivetokstream.backends import sf_adaptok as sf_mod
from adaptivetokstream.backends.contracts import CodecCapabilities
from adaptivetokstream.backends.upstream import SF_ADAPTOK_SHA256


def test_sf_expected_digest_defaults_to_sealed_and_reads_custom_manifest(tmp_path: Path) -> None:
    ckpt = tmp_path / "sf-adaptok.pt"
    ckpt.write_bytes(b"weights")
    assert sf_mod._expected_sf_digest(ckpt) == SF_ADAPTOK_SHA256

    digest = hashlib.sha256(b"weights").hexdigest()
    (tmp_path / "custom_unsealed.json").write_text(json.dumps({
        "schema_version": 1,
        "method": "SF-AdapTok",
        "sealed": False,
        "sha256": digest,
    }))
    assert sf_mod._expected_sf_digest(ckpt) == digest

    (tmp_path / "custom_unsealed.json").write_text(json.dumps({
        "schema_version": 1,
        "method": "SF-AdapTok",
        "sealed": True,
        "sha256": digest,
    }))
    with pytest.raises(ValueError, match="custom_unsealed"):
        sf_mod._expected_sf_digest(ckpt)


def test_pht_tok_loads_custom_unsealed_manifest_and_restores_global_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    img_digest = "a" * 64
    hts_digest = "b" * 64
    for name in ("cvpr2026_image.pth.tar", "pht_tok_hts.pth.tar"):
        (tmp_path / name).write_bytes(b"stub")

    manifest = {
        "schema_version": 1,
        "method": "PHT-Tok",
        "sealed": False,
        "files": {
            "image": {"filename": "cvpr2026_image.pth.tar", "sha256": img_digest},
            "hts": {"filename": "pht_tok_hts.pth.tar", "sha256": hts_digest},
            "ld": {"filename": "pht_tok_ld.pth.tar", "sha256": None},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    def validate_entry(entry: dict, role: str, filename: str, *, digest_required: bool) -> None:
        assert entry.get("filename") == filename
        d = entry.get("sha256")
        if d is None and not digest_required:
            return
        assert isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d)

    def orig_load_manifest() -> dict:
        raise AssertionError("sealed manifest should not be called when unsealed manifest exists")

    config_pkg = SimpleNamespace(
        CHECKPOINT_FILENAMES={
            "image": "cvpr2026_image.pth.tar",
            "ld": "pht_tok_ld.pth.tar",
            "hts": "pht_tok_hts.pth.tar",
        },
        RESET_INTERVAL=128,
        SKIP_THRESHOLD=0.15,
        _validate_entry=validate_entry,
        load_manifest=orig_load_manifest,
    )

    seen: dict[str, dict] = {}

    class FakeEndpoint:
        def __init__(self, **_kwargs):
            seen["manifest"] = config_pkg.load_manifest()
            self.mode = SimpleNamespace(layers=8)
            self.weights = tmp_path
            self.weight_hashes = (img_digest, hts_digest)
            self.model_id = b"12345678"
            self.drec_spec = None

    api_pkg = SimpleNamespace(PHTTok=FakeEndpoint)
    from adaptivetokstream.backends import predictive as pred_mod
    monkeypatch.setattr(pred_mod.PredictiveRuntime, "__init__", lambda self, _f, _d: (
        setattr(self, "torch", SimpleNamespace()),
        setattr(self, "device", "cuda"),
    ) and None)
    monkeypatch.setattr(
        pht_mod,
        "upstream_import",
        lambda name: {
            "pht_tok.api": api_pkg,
            "pht_tok.config": config_pkg,
            "pht_tok.bitstream": SimpleNamespace(),
            "third_party.DCVC.src.utils.transforms": SimpleNamespace(),
            "pht_tok.native.adapter": SimpleNamespace(centered_yuv=lambda *a: None),
        }[name],
    )

    backend = pht_mod.PHTTokBackend(
        "pht_hts", "fp16", CodecCapabilities(8, 8, reference_stage=4), tmp_path, "cuda"
    )
    assert seen["manifest"] == manifest
    assert backend.hashes == (img_digest, hts_digest)
    assert config_pkg.load_manifest is orig_load_manifest

    # Also verify custom drec_spec_v1.json override in drec mode
    (tmp_path / "drec_spec_v1.json").write_text('{"version": "drec-v1"}')
    sentinel_spec = SimpleNamespace(spec_sha256="c" * 64)

    def orig_load_drec(path=None):
        if path is None:
            raise AssertionError("global drec spec should not be called without path")
        return sentinel_spec

    drec_spec_pkg = SimpleNamespace(load_drec_spec=orig_load_drec)

    class FakeDrecEndpoint(FakeEndpoint):
        def __init__(self, **_kwargs):
            super().__init__(**_kwargs)
            self.drec_spec = drec_spec_pkg.load_drec_spec()

    api_pkg.PHTTok = FakeDrecEndpoint
    monkeypatch.setattr(
        pht_mod,
        "upstream_import",
        lambda name: {
            "pht_tok.api": api_pkg,
            "pht_tok.config": config_pkg,
            "pht_tok.bitstream": SimpleNamespace(),
            "pht_tok.drec.spec": drec_spec_pkg,
            "third_party.DCVC.src.utils.transforms": SimpleNamespace(),
            "pht_tok.native.adapter": SimpleNamespace(centered_yuv=lambda *a: None),
        }[name],
    )
    drec_backend = pht_mod.PHTTokBackend(
        "pht_hts", "drec", CodecCapabilities(8, 8, reference_stage=4), tmp_path, "cuda"
    )
    assert "drec-cccccccccccc" in drec_backend.identity.bitstream_config
    assert drec_spec_pkg.load_drec_spec is orig_load_drec
