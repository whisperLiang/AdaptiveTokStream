import json
import os
import subprocess
import sys
from pathlib import Path

import av
import pytest


@pytest.mark.model
@pytest.mark.socket
def test_two_process_real_model_socket_video(tmp_path):
    asset_path = os.environ.get("ATS_PHT_ASSET")
    root = os.environ.get("ATS_PREDICTIVE_WEIGHTS")
    if not asset_path or not root or os.environ.get("ATS_TEST_FAMILY") != "ordered":
        pytest.skip("requires a real PHT-LD A3 L8 VOD asset and Ordered CUDA runtime")
    subprocess.run([sys.executable, "-m", "adaptivetokstream", "socket-demo",
                    "--asset", asset_path, "--backend", "pht_ld", "--checkpoint", str(Path(root) / "a3"),
                    "--timeout", "60", "--output", str(tmp_path)], capture_output=True, check=True,
                   timeout=90)
    report = json.loads((tmp_path / "socket.json").read_bytes())
    assert report["independent_processes"] and report["byte_difference"] == 0
    assert report["sender"]["forward_application_bytes"] == report["receiver"]["forward_application_bytes"]
    for key in ("decoder_source_pixel_reads", "sender_token_reads", "sender_reference_tensor_reads"):
        assert report["receiver"][key] == 0
    with av.open(str(tmp_path / "receiver" / "reconstruction.nut")) as container:
        frames = list(container.decode(video=0))
    assert len(frames) == report["receiver"]["frames"]
    assert all((frame.width, frame.height) == (1920, 1080) for frame in frames)
    assert report["receiver"]["frame_drops"] == 0
