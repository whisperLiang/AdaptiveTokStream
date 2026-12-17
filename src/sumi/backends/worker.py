"""Isolate predictive CUDA graphs and return decoded pixels through pinned shared memory."""

from __future__ import annotations

import ctypes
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


def _load_cudart() -> Any | None:
    for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostRegister.restype = ctypes.c_int
            lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            lib.cudaHostUnregister.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


class _WorkerSlotPool:
    """Persistent pinned shared-memory memmap views in the CUDA decoder subprocess."""

    def __init__(self) -> None:
        self._cudart = _load_cudart()
        self._slots: dict[tuple[str, tuple[int, ...]], tuple[np.memmap, bool]] = {}

    def view(self, output: Path, shape: tuple[int, ...]) -> np.memmap:
        key = (str(output), shape)
        cached = self._slots.get(key)
        if cached is not None:
            return cached[0]
        arr = np.memmap(output, mode="r+", dtype=np.float32, shape=shape)
        pinned = False
        if self._cudart is not None and arr.nbytes > 0:
            rc = int(self._cudart.cudaHostRegister(ctypes.c_void_p(arr.ctypes.data), arr.nbytes, 0))
            pinned = rc == 0
        self._slots[key] = (arr, pinned)
        return arr

    def close(self) -> None:
        for arr, pinned in self._slots.values():
            if pinned and self._cudart is not None:
                self._cudart.cudaHostUnregister(ctypes.c_void_p(arr.ctypes.data))
        self._slots.clear()


def _decode_reply(decoder: Any, pool: _WorkerSlotPool, descriptor: UnitDescriptor, offset: int,
                  payload: bytes, stage: int, render: bool,
                  output: Path | None) -> tuple[DecodeResult, int]:
    import torch

    shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
    view = pool.view(output, shape) if output else None
    result = decoder.decode_fragment(descriptor, offset, payload, stage, render=render,
                                     host_output=view)
    return replace(result, frames=None), int(torch.cuda.max_memory_allocated(decoder.backend.device))


def _decoder_main(connection: Connection, config: Any, settings: RuntimeSettings) -> None:
    import torch

    from .registry import build_backend

    pool = _WorkerSlotPool()
    try:
        settings.apply(torch)
        decoder = build_backend(config).create_decoder()
        connection.send_bytes(b"ready")
        _serve_decoder(connection, decoder, pool)
    except EOFError:
        return
    except (ValueError, RuntimeError, OSError) as error:
        connection.send_bytes(pickle.dumps(error, protocol=5))
    finally:
        pool.close()
        connection.close()


def _serve_decoder(connection: Connection, decoder: Any, pool: _WorkerSlotPool) -> None:
    methods = {"decode": lambda *args: _decode_reply(decoder, pool, *args),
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
        self.storage = tempfile.TemporaryDirectory(prefix="sumi-decode-", dir=shared_root)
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
        self._slots: dict[tuple[int, ...], list[tuple[Path, np.memmap]]] = {}
        self._cursors: dict[tuple[int, ...], int] = {}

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

    def _acquire_slot(self, descriptor: UnitDescriptor) -> tuple[Path, np.memmap]:
        shape = (descriptor.valid_frames, 3, descriptor.height, descriptor.width)
        ring = self._slots.get(shape)
        if ring is None:
            ring_len = 4 if descriptor.valid_frames > 1 else 8
            tag = f"{descriptor.valid_frames}x{descriptor.height}x{descriptor.width}"
            ring = []
            for idx in range(ring_len):
                path = Path(self.storage.name) / f"slot_{tag}_{idx}.rgb"
                arr = np.memmap(path, mode="w+", shape=shape, dtype=np.float32)
                ring.append((path, arr))
            self._slots[shape] = ring
            self._cursors[shape] = 0
        cursor = self._cursors[shape]
        self._cursors[shape] = (cursor + 1) % len(ring)
        return ring[cursor]

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult:
        began = time.perf_counter()
        slot_path, pixels = self._acquire_slot(descriptor) if render else (None, None)
        (result, peak), size = self._call("decode", descriptor, offset, payload, stage,
                                          render, slot_path)
        return self._finish(result, pixels, began, size, peak)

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
        self._slots.clear()
        self._cursors.clear()
        self.connection.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.storage.cleanup()
