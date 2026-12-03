"""Independent 1080p CUDA equivalence and streaming verification for SF-AdapTok v5.2."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from adaptivetokstream.asset import encode_video
from adaptivetokstream.backends.contracts import FrameBatch
from adaptivetokstream.backends.sf_adaptok import TIER_TOKENS, SFAdapTokBackend
from adaptivetokstream.buffer import ProgressiveReceiver
from adaptivetokstream.config import Config, NetworkConfig, StreamingConfig
from adaptivetokstream.media import read_prepared
from adaptivetokstream.simulator import simulate

pytestmark = pytest.mark.model


@pytest.mark.parametrize("variant", ["adaptive", "uniform"])
def test_sf_adaptok_1080p_upstream_equivalence_redecode_and_tail(variant: str, tmp_path: Path) -> None:
    source = os.environ.get("ATS_GPU_FIXTURE")
    checkpoint = os.environ.get("ATS_SF_ADAPTOK_CHECKPOINT")
    if not source or not checkpoint:
        pytest.skip("requires ATS_GPU_FIXTURE and ATS_SF_ADAPTOK_CHECKPOINT")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("SF-AdapTok 1080p verification requires CUDA")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    prepared = read_prepared(Path(source))
    limit = min(9, len(prepared.pts_us))
    rgb = prepared.frames[:limit].copy()
    pts = prepared.pts_us[:limit]

    backend = SFAdapTokBackend(variant, Path(checkpoint), "cuda:0")
    tx = backend.create_encoder()
    rx_prog = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)
    rx_full = ProgressiveReceiver(backend.create_decoder(), backend.identity, backend.capabilities)

    upstream_model = backend.load_model()
    windows = backend.model_config.num_windows((prepared.height, prepared.width))
    up_tx_state = backend.sf.StreamState()

    try:
        for start in range(0, limit, 4):
            stop = min(start + 4, limit)
            batch = FrameBatch(rgb[start:stop], tuple(range(start, stop)), pts[start:stop])
            unit = tx.encode(batch)
            d = unit.descriptor

            clip = (
                torch.from_numpy(batch.frames)
                .cuda()
                .float()
                .div_(255.0)
                .permute(1, 0, 2, 3)
                .unsqueeze(0)
            )
            rx_prog.begin_unit(d)
            prev_stage = 0
            up_rx_entry = up_tx_state
            next_up_state = None

            for stage, win_toks in enumerate(TIER_TOKENS, 1):
                rx_prog.append_bytes(d.unit_id, d.end_offset(prev_stage), unit.delta(prev_stage, stage))
                decoded = rx_prog.decode(d.unit_id, stage)
                prev_stage = stage

                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    if variant == "uniform":
                        enc_up = upstream_model.encode_block(clip, tier=stage - 1, cache=up_rx_entry)
                    else:
                        enc_up = upstream_model.encode_adaptive(
                            clip, total_tokens=win_toks * windows, cache=up_rx_entry,
                        )
                    dec_up = upstream_model.decode_block(enc_up.packet, cache=up_rx_entry)
                    ref_rgb = dec_up.reconstruction[0].transpose(0, 1).float().clamp(0.0, 1.0)
                    next_up_state = enc_up.cache

                max_diff = float((decoded.frames - ref_rgb).abs().max().item())
                assert max_diff == 0.0, f"stage {stage} ({variant}) differed from upstream: {max_diff}"

            rx_full.begin_unit(d)
            rx_full.append_bytes(d.unit_id, 0, unit.payload)
            direct_full = rx_full.decode(d.unit_id, d.full_stage)
            assert float((decoded.frames - direct_full.frames).abs().max().item()) == 0.0
            assert rx_prog.decoder.reference_digest() == tx.reference_digest()  # type: ignore[attr-defined]
            assert rx_full.decoder.reference_digest() == tx.reference_digest()  # type: ignore[attr-defined]

            rx_prog.retire(d.unit_id)
            rx_full.retire(d.unit_id)
            assert next_up_state is not None
            up_tx_state = next_up_state

        # Verify end-to-end VOD asset + dynamic drop trace simulation on the real 9-frame clip
        sub_dir = tmp_path / "prepared_9f"
        sub_dir.mkdir(parents=True)
        (sub_dir / "frames.rgb").write_bytes(rgb.tobytes())
        from adaptivetokstream.backends.upstream import sha256

        meta = {
            **prepared.metadata,
            "length": limit,
            "pts_us": list(pts),
            "source_pts_us": list(pts),
            "storage": "frames.rgb",
            "frames_sha256": sha256(sub_dir / "frames.rgb"),
        }
        (sub_dir / "video.json").write_text(json.dumps(meta))
        short_video = read_prepared(sub_dir)
        asset = encode_video(short_video, backend, tmp_path / "asset", qp=None, gop_frames=8,
                             effective={"backend": "sf_adaptok", "variant": variant})
        cfg = Config(
            network=NetworkConfig(bandwidth_mbps=6.0, rtt_ms=20.0),
            streaming=StreamingConfig(mode="vod", policy="prefix_only", delay_ms=500),
        )
        report = simulate(cfg, backend, tmp_path / "sim", asset_path=asset.path, save_video=False)
        assert report["frames"] == limit and report["frame_drops"] == 0
    finally:
        tx.close()
        rx_prog.close()
        rx_full.close()
