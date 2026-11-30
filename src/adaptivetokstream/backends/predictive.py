"""The frame timeline shared by the two DCVC-derived model families."""

from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .contracts import CodecCapabilities, FrameBatch, ReferenceDependency


def weight_directory(checkpoint: Path, video_file: str) -> Path:
    if checkpoint.is_file():
        if checkpoint.name != video_file:
            raise ValueError(f"checkpoint must identify {video_file}")
        return checkpoint.parent
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"checkpoint directory missing: {checkpoint}")
    return checkpoint


class PredictiveTimeline:
    def __init__(self, capabilities: CodecCapabilities, reset_interval: int):
        self.capabilities = capabilities
        self.reset_interval = reset_interval
        self.reset()

    def reset(self) -> None:
        self.key: ReferenceDependency | None = None
        self.last_frame = -1
        self.first_frame = -1

    def plan(self, frames: FrameBatch, qp: int | None,
             force_intra: bool) -> tuple[bool, bool, int, ReferenceDependency | None]:
        self.capabilities.check_qp(qp)
        first = frames.frame_ids[0]
        intra = force_intra or self.key is None
        self._check_order(first, intra)
        limit = 1 if intra else self.capabilities.frames_per_unit
        if len(frames.frame_ids) > limit:
            raise ValueError(f"native unit accepts at most {limit} new frames")
        version = 0 if self.key is None else self.key.version + int(intra)
        at_reset = not intra and self._reset_due(first, limit)
        return intra, at_reset, version, None if intra else self.key

    def _check_order(self, first: int, intra: bool) -> None:
        if first <= self.last_frame or (not intra and first != self.last_frame + 1):
            raise ValueError("predictive frames must follow their reference or start a new I unit")

    def _reset_due(self, first: int, coded: int) -> bool:
        return self.reset_interval > 0 and (
            first - self.first_frame + coded - 1
        ) % self.reset_interval == 0

    def commit(self, frames: FrameBatch, version: int, intra: bool) -> None:
        first = frames.frame_ids[0]
        if intra:
            self.first_frame = first
        self.key = ReferenceDependency(first, version)
        self.last_frame = frames.frame_ids[-1]


class CudaLane:
    """The upstream graphs require a non-default stream and a single native owner."""

    def __init__(self, torch: Any, device: Any):
        self.torch = torch
        self.stream = torch.cuda.Stream(device=device)

    @contextmanager
    def activate(self):
        cuda = self.torch.cuda
        caller = cuda.current_stream(self.stream.device)
        self.stream.wait_stream(caller)
        try:
            with cuda.device(self.stream.device), cuda.stream(self.stream), self.torch.inference_mode():
                yield
        finally:
            caller.wait_stream(self.stream)
