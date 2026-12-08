import sys
from dataclasses import replace

import pytest

from adaptivetokstream.backends import upstream
from adaptivetokstream.backends.registry import BackendConfig, backends, capabilities


@pytest.mark.parametrize("name,unit,layers,reference,intra_unit,intra_layers", [
    ("sf_adaptok", 4, 7, 1, 4, 7),
    ("pht_ld", 1, 8, 5, 1, 1),
    ("pht_hts", 8, 8, 4, 1, 1),
    ("native_ld", 1, 1, 1, 1, 1),
    ("native_hts", 8, 1, 1, 1, 1),
    ("adaptok_budget", 16, 1, 0, 1, 1),
    ("adaptok", 16, 7, 0, 1, 1),
])
def test_registry_distinguishes_native_units(name, unit, layers, reference, intra_unit, intra_layers):
    caps = capabilities(BackendConfig(name))
    assert name in backends()
    assert (caps.frames_per_unit, caps.layers, caps.reference_stage) == (unit, layers, reference)
    assert (caps.intra_frames_per_unit, caps.intra_layers) == (intra_unit, intra_layers)
    assert caps.supports_qp == (name in ("pht_ld", "pht_hts", "native_ld", "native_hts", "adaptok_budget"))
    assert caps.supports_intra_recovery == (reference > 0)
    assert caps.incremental_entropy_decode == name.startswith("pht")
    assert caps.strict_byte_prefix


@pytest.mark.parametrize("cfg", [BackendConfig("unknown"), BackendConfig(layers=8),
    BackendConfig(variant="s0"), BackendConfig("adaptok", variant="s0"),
    BackendConfig("adaptok_budget", layers=7), BackendConfig("sf_adaptok", reference_stage=2),
    BackendConfig("pht_ld", layers=4),
    BackendConfig("pht_hts", variant="native"), BackendConfig("pht_ld", variant="a3"), BackendConfig("native_ld", reference_stage=1),
    BackendConfig("pht_ld", reference_stage=True), BackendConfig("pht_ld", layers=8.0),
])
def test_invalid_backend_combinations_are_rejected(cfg):
    with pytest.raises(ValueError):
        capabilities(cfg)


def test_pht_tok_negotiates_geometry_independently_of_precision():
    config = BackendConfig("pht_ld", variant="drec", layers=16)
    assert capabilities(config).reference_stage == 10
    assert capabilities(replace(config, reference_stage=3)).reference_stage == 3


def test_one_upstream_runtime_owns_each_python_namespace(monkeypatch, tmp_path):
    checked = []
    monkeypatch.setattr(upstream, "_active", None)
    monkeypatch.setattr(upstream, "checkout", lambda family: tmp_path / family)
    monkeypatch.setattr(upstream, "check_checkout", lambda path, pin: checked.append((path.name, pin)))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    assert upstream.activate("adaptok") == tmp_path / "adaptok"
    assert upstream.activate("adaptok") == tmp_path / "adaptok"
    with pytest.raises(RuntimeError, match="separate Python process"):
        upstream.activate("pht_tok")
    assert checked == [("adaptok", upstream.MAIN), ("AdapTok", upstream.ADAPTOK)]

    checked.clear()
    monkeypatch.setattr(upstream, "_active", None)
    assert upstream.activate("sf_adaptok") == tmp_path / "sf_adaptok"
    assert checked == [("sf_adaptok", upstream.SF_ADAPTOK)]


def test_registry_defaults_to_the_upgraded_pht_tok_and_sf_bundles(monkeypatch, tmp_path):
    from adaptivetokstream.backends import registry

    monkeypatch.delenv("ATS_PHT_TOK_WEIGHTS", raising=False)
    monkeypatch.delenv("ATS_SF_ADAPTOK_WEIGHTS", raising=False)
    monkeypatch.setattr(registry, "_pht_tok", lambda config, caps, checkpoint: (config.backend, caps, checkpoint))
    monkeypatch.setattr(registry, "_sf_adaptok", lambda config, caps, checkpoint: (config.backend, caps, checkpoint))

    backend, caps, checkpoint = registry.build_backend(BackendConfig("pht_hts"))
    assert backend == "pht_hts"
    assert (caps.layers, caps.reference_stage) == (8, 4)
    assert checkpoint == (upstream.ROOT / "artifacts/weights/PHT-Tok").resolve()

    sf_backend, sf_caps, sf_ckpt = registry.build_backend(BackendConfig("sf_adaptok"))
    assert sf_backend == "sf_adaptok"
    assert (sf_caps.layers, sf_caps.reference_stage) == (7, 1)
    assert sf_ckpt == (upstream.ROOT / "artifacts/weights/SF-AdapTok").resolve()

    monkeypatch.setenv("ATS_PHT_TOK_WEIGHTS", str(tmp_path / "custom_pht"))
    monkeypatch.setenv("ATS_SF_ADAPTOK_WEIGHTS", str(tmp_path / "custom_sf"))
    assert registry.build_backend(BackendConfig("pht_hts"))[2] == (tmp_path / "custom_pht").resolve()
    assert registry.build_backend(BackendConfig("sf_adaptok"))[2] == (tmp_path / "custom_sf").resolve()
