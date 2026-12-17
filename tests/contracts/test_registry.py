import sys
from dataclasses import replace

import pytest

from sumi.backends import upstream
from sumi.backends.registry import BackendConfig, backends, capabilities


@pytest.mark.parametrize("name,unit,layers,reference,intra_unit,intra_layers", [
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


@pytest.mark.parametrize("cfg", [BackendConfig("unknown"), BackendConfig(layers=4),
    BackendConfig(variant="s0"), BackendConfig("adaptok", variant="s0"),
    BackendConfig("adaptok_budget", layers=7),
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


def test_registry_defaults_to_the_upgraded_pht_tok_bundle(monkeypatch, tmp_path):
    from sumi.backends import registry

    monkeypatch.delenv("SUMI_PHT_TOK_WEIGHTS", raising=False)
    monkeypatch.setattr(registry, "_pht_tok", lambda config, caps, checkpoint: (config.backend, caps, checkpoint))

    backend, caps, checkpoint = registry.build_backend(BackendConfig("pht_hts"))
    assert backend == "pht_hts"
    assert (caps.layers, caps.reference_stage) == (8, 4)
    assert checkpoint == (upstream.ROOT / "artifacts/weights/PHT-Tok").resolve()

    monkeypatch.setenv("SUMI_PHT_TOK_WEIGHTS", str(tmp_path / "custom_pht"))
    assert registry.build_backend(BackendConfig("pht_hts"))[2] == (tmp_path / "custom_pht").resolve()
