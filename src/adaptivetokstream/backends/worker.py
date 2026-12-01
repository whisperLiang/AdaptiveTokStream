"""Isolate predictive CUDA graphs and return decoded pixels through shared memory."""

from __future__ import annotations

import multiprocessing as mp
import pickle
import tempfile
import time
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import DecodeResult, UnitDescriptor
from .predictive import RuntimeSettings


def _decode_reply(decoder, descriptor: UnitDescriptor, offset: int, payload: bytes, stage: int,
                  render: bool, output: Path | None) -> tuple[DecodeResult, int]:
    import torch

    shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
    view = np.memmap(output, mode="r+", dtype=np.float32, shape=shape) if output else None
    result = decoder.decode_fragment(descriptor, offset, payload, stage, render=render,
                                     host_output=view)
    return replace(result, frames=None), int(torch.cuda.max_memory_allocated(decoder.backend.device))


def _decoder_main(connection: Connection, config: Any, settings: RuntimeSettings) -> None:
    import torch

    from .registry import build_backend

    try:
        settings.apply(torch)
        decoder = build_backend(config).create_decoder()
        connection.send_bytes(b"ready")
        _serve_decoder(connection, decoder)
    except EOFError:
        return
    except (ValueError, RuntimeError, OSError) as error:
        connection.send_bytes(pickle.dumps(error, protocol=5))
    finally:
        connection.close()


def _serve_decoder(connection: Connection, decoder: Any) -> None:
    methods = {"decode": lambda *args: _decode_reply(decoder, *args),
               "reset": decoder.reset, "retire": decoder.retire, "close": decoder.close}
    if hasattr(decoder, "reference_digest"):
        methods["reference_digest"] = decoder.reference_digest
    while True:
        method, args = pickle.loads(connection.recv_bytes())
        try:
            result = methods[method](*args)
        except (ValueError, RuntimeError, OSError) as error:
            result = error
        connection.send_bytes(pickle.dumps(result, protocol=5))
        if method == "close":
            return


class IsolatedDecoder:
    def __init__(self, config: Any):
        import torch

        began = time.perf_counter()
        context = mp.get_context("spawn")
        shared_root = "/dev/shm" if Path("/dev/shm").is_dir() else None
        self.storage = tempfile.TemporaryDirectory(prefix="ats-decode-", dir=shared_root)
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_decoder_main,
                                       args=(child, config, RuntimeSettings.current(torch)), daemon=True)
        self.process.start()
        child.close()
        try:
            reply = self._receive()
            if reply != b"ready":
                raise pickle.loads(reply)
        except BaseException:
            self._stop()
            raise
        self.startup_ms = (time.perf_counter() - began) * 1000
        self.ipc_ms = 0.0
        self.ipc_bytes = 0
        self.shared_output_bytes = 0
        self.peak_worker_gpu_bytes = 0

    def _receive(self) -> bytes:
        if not self.connection.poll(240):
            raise TimeoutError("isolated decoder did not respond")
        return self.connection.recv_bytes()

    def _call(self, method: str, *args: Any) -> tuple[Any, int]:
        request = pickle.dumps((method, args), protocol=5)
        self.connection.send_bytes(request)
        wire = self._receive()
        result = pickle.loads(wire)
        if isinstance(result, Exception):
            raise result
        return result, len(request) + len(wire)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult:
        began = time.perf_counter()
        output = Path(self.storage.name) / f"{descriptor.unit_id}.rgb"
        pixels = self._output_array(descriptor, output) if render else None
        try:
            (result, peak), size = self._call("decode", descriptor, offset, payload, stage,
                                              render, output if render else None)
        finally:
            # An existing mapping owns its pages even after the shared name is unlinked.
            output.unlink(missing_ok=True)
        return self._finish(result, pixels, began, size, peak)

    @staticmethod
    def _output_array(descriptor: UnitDescriptor, output: Path) -> np.memmap:
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        return np.memmap(output, mode="w+", shape=shape, dtype=np.float32)

    def _finish(self, result: DecodeResult, pixels: np.memmap | None,
                began: float, size: int, peak: int) -> DecodeResult:
        elapsed_ms = (time.perf_counter() - began) * 1000
        native_ms = result.cost.native_ms or result.cost.elapsed_ms
        ipc = max(0.0, elapsed_ms - native_ms)
        shared_bytes = 0 if pixels is None else pixels.nbytes
        self.ipc_ms += ipc
        self.ipc_bytes += size
        self.shared_output_bytes += shared_bytes
        self.peak_worker_gpu_bytes = max(self.peak_worker_gpu_bytes, peak)
        return replace(result, frames=pixels,
                       cost=replace(result.cost, elapsed_ms=elapsed_ms, ipc_ms=ipc,
                                    ipc_bytes=size, native_ms=native_ms,
                                    shared_output_bytes=shared_bytes))

    def retire(self, unit_id: int) -> None:
        self._call("retire", unit_id)

    def reference_digest(self) -> str:
        digest, _ = self._call("reference_digest")
        return str(digest)

    def reset(self) -> None:
        self._call("reset")

    def close(self) -> None:
        try:
            if self.process.is_alive():
                self._call("close")
        finally:
            self._stop()

    def _stop(self) -> None:
        self.connection.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.storage.cleanup()
