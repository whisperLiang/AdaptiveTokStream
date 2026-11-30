from dataclasses import replace

from adaptivetokstream.asset import cache_key
from adaptivetokstream.backends.registry import BackendConfig
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.media import write_json


def test_replay_only_resumes_a_complete_matching_result(tmp_path, prepared, fake_backend):
    from adaptivetokstream.experiments import replay_identity, replay_is_complete

    trace = tmp_path / "trace.txt"
    trace.write_text("0 3\n1 2\n")
    prior = tmp_path / "prior.json"
    prior.write_text('{"qp": 32}')
    config = Config(BackendConfig("adaptok"), NetworkConfig(trace_path=trace),
                    StreamingConfig(mode="live", delay_ms=500), seed=11)
    codec = fake_backend()

    def identity(options=config):
        return cache_key(replay_identity(options, codec, prepared, prior, None, None, perceptual=True))

    key = identity()
    result = tmp_path / "result"
    write_json(result / "simulation.json", {"cache_key": key})
    assert not replay_is_complete(result, key)
    evaluation = result / "evaluation/evaluation.json"
    write_json(evaluation, {"cache_key": "an earlier run"})
    assert not replay_is_complete(result, key)
    write_json(evaluation, {"cache_key": key})
    assert replay_is_complete(result, key)

    assert identity(replace(config, streaming=replace(config.streaming, delay_ms=1000))) != key
    trace.write_text("0 3\n1 7\n")
    assert not replay_is_complete(result, identity())
    trace.write_text("0 3\n1 2\n")
    prior.write_text('{"qp": 30}')
    assert not replay_is_complete(result, identity())
