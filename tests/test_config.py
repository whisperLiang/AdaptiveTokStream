
import pytest

from sumi.backends.registry import BackendConfig
from sumi.config import Config, NetworkConfig, StreamingConfig, load_config


@pytest.mark.parametrize("name,value", [
    ("bandwidth_mbps", 0), ("initial_estimate_mbps", -1), ("rtt_ms", -1),
    ("jitter_ms", -1), ("ewma_alpha", 0), ("ewma_alpha", 1.1), ("rtt_ms", float("nan")),
])
def test_invalid_network_configuration_rejected(name, value):
    with pytest.raises(ValueError):
        NetworkConfig(**{name: value})


@pytest.mark.parametrize("name,value", [
    ("mode", "wave"), ("policy", "unknown"), ("delay_ms", -1), ("horizon_ms", 0),
    ("max_bytes", 0), ("max_units", 0), ("feedback_ms", 0), ("gop_frames", -1),
])
def test_inconsistent_domain_configuration_rejected(name, value):
    with pytest.raises(ValueError):
        StreamingConfig(**{name: value})


def test_adaptok_does_not_accept_a_fake_qp():
    with pytest.raises(ValueError, match="QP"):
        Config(codec=BackendConfig("adaptok"), streaming=StreamingConfig(qp=32)).validate()
    assert Config(streaming=StreamingConfig(mode="live")).validate().streaming.mode == "live"


def test_config_rejects_unknown_fields(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("codec:\n  tail_groups: 4\n")
    with pytest.raises(ValueError, match="tail_groups"):
        load_config(path)
