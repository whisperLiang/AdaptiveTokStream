from dataclasses import replace
from pathlib import Path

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


def test_warm_live_uses_two_train_units_and_clears_the_reference_chain(prepared, fake_backend, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.replay_batch import warm_live

    backend = fake_backend(8)
    encoder, decoder = backend.create_encoder(), backend.create_decoder()
    encode, decode = encoder.encode, decoder.decode_fragment
    events = []

    def encoded(frames, **kwargs):
        events.append(("encode", frames.frame_ids))
        return encode(frames, **kwargs)

    def decoded(descriptor, offset, payload, stage, **kwargs):
        events.append(("decode", descriptor.unit_id, stage))
        return decode(descriptor, offset, payload, stage, **kwargs)

    monkeypatch.setattr(encoder, "encode", encoded)
    monkeypatch.setattr(decoder, "decode_fragment", decoded)
    monkeypatch.setattr(encoder, "reset", lambda: events.append("reset encode"))
    monkeypatch.setattr(decoder, "reset", lambda: events.append("reset decode"))
    evidence = warm_live(backend, prepared, encoder, decoder)
    assert evidence["source_sha256"] == prepared.metadata["frames_sha256"]
    assert evidence["units"] == 2
    assert [row for row in events if row[0] == "encode"] == [
        ("encode", tuple(range(8))), ("encode", tuple(range(8, 16)))]
    assert events[-2:] == ["reset decode", "reset encode"]
