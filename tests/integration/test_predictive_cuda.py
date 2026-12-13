"""Byte-for-byte and reference checks against pinned upstream CUDA endpoints."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.registry import BackendConfig, build_backend
from adaptivetokstream.backends.upstream import checkout, upstream_import
from adaptivetokstream.backends.worker import IsolatedDecoder
from adaptivetokstream.buffer import ProgressiveReceiver

pytestmark = pytest.mark.model


@pytest.fixture
def inputs():
    if not os.environ.get("ATS_GPU_FIXTURE") or not os.environ.get("ATS_PREDICTIVE_WEIGHTS"):
        pytest.skip("requires ATS_GPU_FIXTURE and ATS_PREDICTIVE_WEIGHTS for CUDA test")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("native predictive network requires CUDA")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    folder = Path(os.environ["ATS_GPU_FIXTURE"])
    source = np.load(folder / "frames.npy", mmap_mode="r")[:19].copy()
    metadata = json.loads((folder / "video.json").read_text())
    return torch, source, tuple(metadata["pts_us"][:19]), metadata["frames_sha256"]


def archive(name, input_digest, records, identity):
    if output := os.environ.get("ATS_TEST_EVIDENCE"):
        p = Path(output) / f"{name}-equivalence.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"input_sha256": input_digest, "weights": identity.weights_sha256,
                                 "records": records}, indent=2) + "\n")


def batches(rgb, pts, delay):
    index = 0
    while index < len(rgb):
        intra = index in (0, 1 + 2 * delay)
        count = 1 if intra else min(delay, len(rgb) - index)
        end = index + count
        yield FrameBatch(rgb[index:end], tuple(range(index, end)), pts[index:end]), intra
        index = end


@pytest.mark.parametrize("backend,variant,layers", [
    ("pht_ld", "fp16", 8), ("pht_hts", "fp16", 8),
    ("pht_ld", "fp16", 16), ("pht_hts", "fp16", 16),
    ("pht_ld", "drec", 8), ("pht_hts", "drec", 8),
])
def test_pht_tok_native_bytes_incremental_and_dynamic_reference(inputs, backend, variant, layers):
    if os.environ.get("ATS_TEST_FAMILY") != "pht_tok":
        pytest.skip("run PHT-Tok and official CUDA extensions in separate interpreters")
    torch, rgb, pts, input_digest = inputs
    weights = Path(os.environ["ATS_PREDICTIVE_WEIGHTS"])
    b = build_backend(BackendConfig(backend, variant, layers, checkpoint=weights))
    tx = b.create_encoder()
    rx = ProgressiveReceiver(b.create_decoder(), b.identity, b.capabilities)
    independent = ProgressiveReceiver(b.create_decoder(), b.identity, b.capabilities)
    api = upstream_import("pht_tok.api")
    native = api.PHTTok(backend.removeprefix("pht_"), weights, layers=layers,
                        reference_layers=b.capabilities.reference_stage, precision=variant)
    records = []
    for n, (batch, intra) in enumerate(batches(rgb, pts, b.capabilities.frames_per_unit)):
        qp = (16, 32, 48, 63)[n % 4]
        began = time.perf_counter()
        packet = tx.encode(batch, qp=qp, force_intra=intra)
        torch.cuda.synchronize()
        encode_ms = (time.perf_counter() - began) * 1000
        d = packet.descriptor
        expected = native.encode(torch.from_numpy(batch.frames), qp=qp, intra=intra)
        assert packet.payload == expected.data
        assert tuple(x.end_offset for x in d.prefixes) == expected.prefix_boundaries
        rx.begin_unit(d)
        independent.begin_unit(d)
        for stage in sorted({1, d.reference_stage, d.full_stage}):
            previous = rx.states[d.unit_id].received_stage
            offset = d.end_offset(previous)
            delta = packet.delta(previous, stage)
            cut = len(delta) // 2
            if cut:
                rx.append_bytes(d.unit_id, offset + cut, delta[cut:])
                assert rx.states[d.unit_id].received_stage == previous
            rx.append_bytes(d.unit_id, offset, delta[:cut] if cut else delta)
            got = rx.decode(d.unit_id, stage)
            canon = native.decode(delta, new_unit=not previous, offset=offset).frames
            assert torch.equal(canon, got.frames)
            if stage >= d.reference_stage:
                assert rx.decoder.reference_digest() == tx.reference_digest()
        independent.append_bytes(d.unit_id, 0, packet.payload)
        full = independent.decode(d.unit_id, d.full_stage)
        assert torch.equal(full.frames, got.frames)
        assert independent.decoder.reference_digest() == tx.reference_digest()
        records.append({"unit": d.unit_id, "frames": d.valid_frames, "qp": qp, "intra": intra,
                        "encode_ms": encode_ms, "full_decode_ms": full.cost.elapsed_ms,
                        "stages": d.full_stage, "reference_stage": d.reference_stage,
                        "native_bytes": d.full_size, "reference_drift": 0,
                        "psnr": -10 * torch.log10((full.frames.clamp(0, 1) -
                                     torch.from_numpy(batch.frames).cuda().float()/255).square().mean()).item()})
        rx.retire(d.unit_id)
        independent.retire(d.unit_id)
    archive(f"{backend}-{variant}-l{layers}", input_digest, records, b.identity)


@pytest.mark.parametrize("name", ["pht_ld", "pht_hts"])
def test_pht_tok_isolated_worker_matches_gpu_output_and_recovers(inputs, name):
    if os.environ.get("ATS_TEST_FAMILY") != "pht_tok":
        pytest.skip("run PHT-Tok and official CUDA extensions in separate interpreters")
    torch, rgb, pts, _ = inputs
    backend = build_backend(BackendConfig(name, checkpoint=Path(os.environ["ATS_PREDICTIVE_WEIGHTS"])))
    encoder = backend.create_encoder()
    direct = backend.create_decoder()
    worker = backend.create_decoder(isolated=True)
    try:
        assert isinstance(worker, IsolatedDecoder)
        first, second = list(batches(rgb, pts, backend.capabilities.frames_per_unit))[:2]
        intra = encoder.encode(first[0], qp=32, force_intra=True)
        predict = encoder.encode(second[0], qp=48)
        with pytest.raises(ValueError, match="requires a matching legal byte prefix"):
            worker.decode_fragment(intra.descriptor, 0, intra.payload[:-1], 1)
        for unit in (intra, predict):
            d = unit.descriptor
            rgb_gpu = direct.decode_fragment(d, 0, unit.payload, d.full_stage).frames
            offset = 0
            for stage in range(1, d.full_stage + 1):
                stop = d.end_offset(stage)
                visible = stage == d.full_stage
                result = worker.decode_fragment(d, offset, unit.payload[offset:stop], stage, render=visible)
                assert result.reference_committed == (stage >= d.reference_stage)
                if result.reference_committed:
                    assert worker.reference_digest() == direct.reference_digest()
                assert (result.frames is None) == (not visible)
                offset = stop
            assert isinstance(result.frames, np.memmap)
            assert result.cost.shared_output_bytes == result.frames.nbytes
            assert torch.equal(rgb_gpu.cpu(), torch.from_numpy(result.frames))
            worker.retire(d.unit_id)
            direct.retire(d.unit_id)
    finally:
        worker.close()
        direct.close()
        encoder.close()


@pytest.mark.parametrize("name", ["native_ld", "native_hts"])
@pytest.mark.parametrize("variant,weight_env", [("drec", "ATS_OFFICIAL_WEIGHTS"),
                                                ("matched-drec", "ATS_PREDICTIVE_WEIGHTS")])
def test_pht_tok_native_drec_controls(inputs, name, variant, weight_env):
    if os.environ.get("ATS_TEST_FAMILY") != "pht_tok" or not os.environ.get(weight_env):
        pytest.skip(f"requires PHT-Tok and {weight_env}")
    torch, rgb, pts, _ = inputs
    backend = build_backend(BackendConfig(name, variant, checkpoint=Path(os.environ[weight_env])))
    mode = name.removeprefix("native_")
    kind = "configs/baselines/dcvc_uf.json" if variant == "drec" else "pht_tok/manifest.json"
    group = "weights" if variant == "drec" else "files"
    weights = json.loads((checkout("pht_tok") / kind).read_bytes())[group]
    assert backend.identity.weights_sha256[1] == weights[mode]["sha256"]
    tx = backend.create_encoder()
    rx = backend.create_decoder()
    peer = backend.create_decoder()
    previous_digest = None
    try:
        for batch, intra in batches(rgb, pts, backend.capabilities.frames_per_unit):
            unit = tx.encode(batch, qp=32, force_intra=intra)
            result = rx.decode_fragment(unit.descriptor, 0, unit.payload, 1)
            control = peer.decode_fragment(unit.descriptor, 0, unit.payload, 1)
            assert torch.equal(result.frames, control.frames)
            assert result.reference_committed
            digest = tx.reference_digest()
            assert digest and digest != previous_digest
            assert digest == rx.reference_digest() == peer.reference_digest()
            previous_digest = digest
    finally:
        for endpoint in (tx, rx, peer):
            endpoint.close()


@pytest.mark.parametrize("name", ["native_ld", "native_hts"])
def test_native_dcvc_bytes_and_frames(inputs, name, tmp_path):
    if os.environ.get("ATS_TEST_FAMILY") != "native":
        pytest.skip("run native and PHT-Tok CUDA extensions in separate interpreters")
    torch, rgb, pts, input_digest = inputs
    b = build_backend(BackendConfig(name, checkpoint=Path(os.environ["ATS_PREDICTIVE_WEIGHTS"])))
    weights = Path(os.environ["ATS_PREDICTIVE_WEIGHTS"])
    subprocess.run([sys.executable, str(Path(__file__).with_name("native_control.py")),
                    name, str(weights), os.environ["ATS_GPU_FIXTURE"], str(tmp_path)], check=True)
    timing = json.loads((tmp_path / "timings.json").read_bytes())
    tx = b.create_encoder()
    rx = ProgressiveReceiver(b.create_decoder(isolated=True), b.identity, b.capabilities)
    records = []
    try:
        for n, (batch, intra) in enumerate(batches(rgb, pts, b.capabilities.frames_per_unit)):
            qp = (16, 32, 48, 63)[n % 4]
            started = time.perf_counter()
            unit = tx.encode(batch, qp=qp, force_intra=intra)
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - started) * 1000
            d = unit.descriptor
            expected = (tmp_path / f"{d.unit_id}.bin").read_bytes()
            pixels = np.load(tmp_path / f"{d.unit_id}.npy")
            assert unit.prefix(1) == expected
            rx.begin_unit(d)
            rx.append_bytes(d.unit_id, 0, expected)
            result = rx.decode(d.unit_id, 1)
            np.testing.assert_array_equal(result.frames, pixels)
            assert result.cost.ipc_bytes < d.full_size + 4096
            assert result.cost.shared_output_bytes == pixels.nbytes
            assert isinstance(result.frames, np.memmap)
            source = batch.frames.astype(np.float32) / 255
            records.append({"unit": d.unit_id, "frames": d.valid_frames, "qp": qp, "intra": intra,
                            "encode_ms": enc_ms, "decode_ms": result.cost.elapsed_ms,
                            "native_control": timing[n], "ipc_ms": result.cost.ipc_ms,
                            "ipc_bytes": result.cost.ipc_bytes, "native_bytes": d.full_size,
                            "psnr": float(-10 * np.log10(
                                np.square(source - pixels.clip(0, 1)).mean()))})
            rx.retire(d.unit_id)
    finally:
        rx.close()
        tx.close()
    archive(name, input_digest, records, b.identity)


def test_compact_ld_native_roundtrip_and_references(inputs):
    """Repack real PHT2 records, including all incremental decode boundaries."""
    from fractions import Fraction

    from adaptivetokstream.backends.ld_wire import compact_unit, native_fragment
    from adaptivetokstream.protocol import Hello, data_wire_bytes, read_unit, write_unit

    if os.environ.get("ATS_TEST_FAMILY") != "pht_tok":
        pytest.skip("PHT-Tok GPU runtime required")
    torch, rgb, pts, input_digest = inputs
    weights = Path(os.environ["ATS_PREDICTIVE_WEIGHTS"])
    b = build_backend(BackendConfig("pht_ld", "drec", 8, checkpoint=weights))
    tx = b.create_encoder()
    rx = ProgressiveReceiver(b.create_decoder(), b.identity, b.capabilities)
    control = ProgressiveReceiver(b.create_decoder(), b.identity, b.capabilities)
    hello = Hello(1, b.identity, b.capabilities, rgb.shape[-1], rgb.shape[-2],
                  Fraction(30), pts, "live", 400)
    records = []
    for n, (batch, intra) in enumerate(batches(rgb, pts, 1)):
        qp = (16, 32, 48, 63)[n % 4]
        ref = (5, 1, 2)[n % 3]
        u = tx.encode(batch, qp=qp, force_intra=intra, reference_stage=ref)
        wire = u if intra else compact_unit(u)
        d = read_unit(write_unit(wire.descriptor)[5:], hello)
        assert d == wire.descriptor
        rx.begin_unit(d)
        control.begin_unit(u.descriptor)
        for stage in range(1, d.full_stage + 1):
            start = d.end_offset(stage - 1)
            stop = d.end_offset(stage)
            delta = wire.payload[start:stop]
            old = u.descriptor.end_offset(stage - 1)
            native_bytes = u.payload[old:u.descriptor.end_offset(stage)]
            if not intra:
                assert native_fragment(d, start, delta, stage) == (u.descriptor, old, native_bytes)
            rx.append_bytes(n, start, delta)
            control.append_bytes(n, old, native_bytes)
            got = rx.decode(n, stage)
            expected = control.decode(n, stage)
            assert torch.equal(got.frames, expected.frames)
            if stage >= d.reference_stage:
                assert rx.decoder.reference_digest() == tx.reference_digest()
            records.append({
                "unit": n, "qp": qp, "stage": stage, "reference_stage": d.reference_stage,
                "native_wire_B": len(write_unit(u.descriptor)) + data_wire_bytes(u.descriptor.end_offset(stage)),
                "compact_wire_B": len(write_unit(d)) + data_wire_bytes(stop),
                "identical_pixels": True,
            })
        rx.retire(n)
        control.retire(n)
    archive("compact-ld", input_digest, records, b.identity)
