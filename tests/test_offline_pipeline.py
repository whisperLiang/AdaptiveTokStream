import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.model
def test_cli_offline_profiles_real_frames_and_serializes_valid_pts(tmp_path):
    if os.environ.get("ATS_TEST_FAMILY") != "ordered":
        pytest.skip("run with the pinned Ordered CUDA environment")
    video = Path(os.environ["ATS_GPU_FIXTURE"])
    weights = Path(os.environ["ATS_PREDICTIVE_WEIGHTS"]) / "a3"
    common = ["--backend", "pht_hts", "--checkpoint", str(weights)]
    asset, rd, sim, evaluation = [tmp_path / v for v in ("asset", "rd", "sim", "evaluation")]

    def run(name, *args):
        subprocess.run([sys.executable, "-m", "adaptivetokstream", name, *common, *map(str, args)],
                       capture_output=True, check=True, timeout=120)

    run("encode-video", "--prepared", video, "--output", asset)
    run("profile-codec", "--prepared", video, "--asset", asset, "--output", rd, "--psnr-only")
    run("simulate", "--asset", asset, "--rd", rd / "rd.json", "--output", sim, "--save-video")
    run("evaluate", "--prepared", video, "--reconstruction", sim / "reconstruction.nut",
        "--log", sim / "simulation.json", "--output", evaluation, "--psnr-only")
    result = json.loads((evaluation / "evaluation.json").read_bytes())
    assert result["frames"] == len(json.loads((video / "video.json").read_bytes())["pts_us"])
    assert result["actual_displayed_quality"]["pooled_psnr"] > 0
