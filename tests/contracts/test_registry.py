from dataclasses import replace

import pytest

from adaptivetokstream.backends.registry import BackendConfig, backends, capabilities


@pytest.mark.parametrize("name,unit,layers,reference", [
    ("adaptok", 16, 7, 0), ("pht_ld", 1, 8, 5), ("pht_hts", 8, 16, 8),
    ("native_ld", 1, 1, 1), ("native_hts", 8, 1, 1),
])
def test_registry_distinguishes_native_units(name, unit, layers, reference):
    caps = capabilities(BackendConfig(name))
    assert name in backends()
    assert (caps.frames_per_unit, caps.layers, caps.reference_stage) == (unit, layers, reference)
    assert caps.supports_qp == (reference > 0)
    assert caps.supports_intra_recovery == (reference > 0)
    assert caps.incremental_entropy_decode == name.startswith("pht")
    assert caps.strict_byte_prefix


@pytest.mark.parametrize("cfg", [BackendConfig("unknown"), BackendConfig(layers=8),
    BackendConfig(variant="s0"), BackendConfig("pht_ld", layers=4),
    BackendConfig("pht_hts", variant="native"), BackendConfig("native_ld", reference_stage=1),
    BackendConfig("pht_ld", reference_stage=True), BackendConfig("pht_ld", layers=8.0),
])
def test_invalid_backend_combinations_are_rejected(cfg):
    with pytest.raises(ValueError):
        capabilities(cfg)


def test_ordered_variant_can_change_real_reference_stage():
    config = BackendConfig("pht_ld", variant="a4", layers=16)
    assert capabilities(config).reference_stage == 10
    assert capabilities(replace(config, reference_stage=3)).reference_stage == 3
