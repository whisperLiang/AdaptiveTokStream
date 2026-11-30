"""Independent 1080p reconstruction against CP-AdapTok main."""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from adaptivetokstream.backends.adaptok import BUDGETS, AdapTokBackend, deserialize_layers
from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.upstream import upstream_import

pytestmark = pytest.mark.model


@pytest.mark.parametrize("stride,tiles", [(128, 135), (96, 220)])
def test_adaptok_native_equivalence_and_tail(stride, tiles):
    source = os.environ.get("ATS_GPU_FIXTURE")
    checkpoint = os.environ.get("ATS_ADAPTOK_CHECKPOINT")
    if not source or not checkpoint:
        pytest.skip("requires ATS_GPU_FIXTURE and verified official AdapTok checkpoint")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("official 1080p comparison requires CUDA")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepared = Path(source)
    rgb = np.load(prepared / "frames.npy", mmap_mode="r")[:17].copy()
    metadata = json.loads((prepared / "video.json").read_text())
    pts = tuple(metadata["pts_us"][:17])
    backend = AdapTokBackend(stride, Path(checkpoint), "cuda:0", 8)
    encoder = backend.create_encoder()
    decoder = backend.create_decoder()
    native = upstream_import("baselines.adaptok.reconstruction")
    layout = encoder.tiling.TileLayout(1080, 1920, 128, stride)
    assert len(layout.coordinates) == tiles
    official = encoder.adapter

    def encode_ids(tiles):
        encoded = official.encode(tiles)
        ids = encoded["bottleneck_rep"].reshape(len(tiles), -1)
        return {"encoded": official.model.bottleneck.decode(ids)}

    native_id_path = SimpleNamespace(
        encode=encode_ids, decode=official.decode, device=official.device,
        frame_num=official.frame_num, input_size=official.input_size,
    )
    records = []
    for window in encoder.reader.temporal_windows(torch.from_numpy(rgb).cuda().float().div_(255)):
        start, valid = window.offset, window.valid_frames
        batch = FrameBatch(rgb[start:start + valid], tuple(range(start, start + valid)),
                           pts[start:start + valid])
        began = time.perf_counter()
        encoded = encoder.encode(batch)
        encode_ms = 1000 * (time.perf_counter() - began)
        reference, timings = native.reconstruct_window(window.frames, native_id_path, layout,
                                                       BUDGETS, backend.batch_size)
        raw, raw_cost = native.reconstruct_window(window.frames, official, layout,
                                                 BUDGETS[-3:], backend.batch_size)
        record = {"frames": valid, "pts_us": list(batch.pts_us), "encode_ms": encode_ms,
                  "tile_count": tiles, "strict_equal_native_id_path": True, "native_id": timings, "native_forward": raw_cost,
                  "raw_forward_max_abs": {budget: (reference[budget] - pixels).abs().max().item()
                                          for budget, pixels in raw.items()}, "stages": []}
        original_ids = encoder._encode_tiles(window.frames, layout)
        recovered = deserialize_layers(encoded.payload, encoded.descriptor.prefixes, tiles, stride,
                                       1920, 1080, valid)
        np.testing.assert_array_equal(recovered, original_ids)
        for stage, budget in enumerate(BUDGETS, 1):
            decoded = decoder.decode_fragment(encoded.descriptor, 0, encoded.prefix(stage), stage)
            assert decoded.frames.shape == (valid, 3, 1080, 1920)
            assert torch.equal(decoded.frames, reference[budget][:valid])
            native_mask = encoder.adapter.budget_mask(budget, 1).reshape(1, 4, 512)
            assert native_mask[0, 0].sum().item() == budget // 4
            record["stages"].append({"stage": stage, "budget": budget,
                                     "bytes": len(encoded.prefix(stage)),
                                     "psnr": -10 * torch.log10(
                                         (decoded.frames - window.frames[:valid]).square().mean()
                                     ).item(), "decode_ms": decoded.cost.elapsed_ms})
            del decoded
        records.append(record)
        del reference, raw
    assert [row["frames"] for row in records] == [16, 1]
    state = encoder.adapter.verify_unchanged()
    assert decoder.adapter.verify_unchanged()["weights_unchanged"]
    if evidence := os.environ.get("ATS_TEST_EVIDENCE"):
        path = Path(evidence) / f"adaptok-s{stride}-equivalence.json"
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps({"input": metadata["frames_sha256"], "records": records,
                                    "model": state["model_safetensors_sha256"],
                                    "unchanged": True}, indent=2) + "\n")
