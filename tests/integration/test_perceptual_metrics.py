import os
from pathlib import Path

import numpy as np
import pytest

from adaptivetokstream.metrics import QualityMetrics


@pytest.mark.model
def test_raster_metrics_keep_exact_values_when_reusing_reference_features():
    if "ATS_GPU_FIXTURE" not in os.environ:
        pytest.skip("requires the audited native 1080p frame fixture and CUDA metrics runtime")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("1080p full-resolution metric parity requires CUDA")
    torch.set_num_threads(4)
    rgb = np.load(Path(os.environ["ATS_GPU_FIXTURE"]) / "frames.npy", mmap_mode="c")[:2]
    candidates = [np.roll(rgb, shift=2, axis=-1), np.roll(rgb, shift=3, axis=-2)]
    probe = QualityMetrics("cuda:0")
    sequential = [probe.frames(rgb, r) for r in candidates]
    reused = probe.compare_prefixes(rgb, candidates)
    assert reused == sequential
