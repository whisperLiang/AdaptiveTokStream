"""Process isolation for official CUDA graphs that share a native tensor pool."""

from __future__ import annotations

import multiprocessing as mp
import pickle
import time
from dataclasses import replace
from multiprocessing.connection import Connection
from typing import Any

from .contracts import DecodeResult, UnitDescriptor


def _decoder_main(connection: Connection, config: Any) -> None:
    from .registry import build_backend

    try:
        decoder = build_backend(config).create_decoder()
        connection.send_bytes(b"ready")
        while True:
            method, args, kwargs = pickle.loads(connection.recv_bytes())
            if method == "close":
                decoder.close()
                connection.send_bytes(pickle.dumps(None))
                return
            result = getattr(decoder, method)(*args, **kwargs)
            if isinstance(result, DecodeResult) and result.frames is not None:
                result = replace(result, frames=result.frames.cpu().numpy())
            connection.send_bytes(pickle.dumps(result, protocol=5))
    except EOFError:
        return
    except (ValueError, RuntimeError, OSError) as error:
        connection.send_bytes(pickle.dumps(error, protocol=5))
    finally:
        connection.close()


class IsolatedDecoder:
    def __init__(self, config: Any):
        began = time.perf_counter()
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_decoder_main, args=(child, config), daemon=True)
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

    def _receive(self) -> bytes:
        if not self.connection.poll(240):
            raise TimeoutError("isolated decoder did not respond")
        return self.connection.recv_bytes()

    def _call(self, method: str, *args: Any, **kwargs: Any) -> tuple[Any, float, int]:
        began = time.perf_counter()
        request = pickle.dumps((method, args, kwargs), protocol=5)
        self.connection.send_bytes(request)
        wire = self._receive()
        result = pickle.loads(wire)
        if isinstance(result, Exception):
            raise result
        return result, (time.perf_counter() - began) * 1000, len(request) + len(wire)

    def decode_fragment(self, descriptor: UnitDescriptor, offset: int, payload: bytes,
                        stage: int, *, render: bool = True) -> DecodeResult:
        result, elapsed_ms, size = self._call("decode_fragment", descriptor, offset, payload,
                                               stage, render=render)
        ipc = max(0.0, elapsed_ms - result.cost.elapsed_ms)
        self.ipc_ms += ipc
        self.ipc_bytes += size
        return replace(result, cost=replace(result.cost, elapsed_ms=elapsed_ms, ipc_ms=ipc,
                                             ipc_bytes=size, native_ms=result.cost.elapsed_ms))

    def retire(self, unit_id: int) -> None:
        # Native DCVC has no per-unit session to retire. Its reference stays in the worker.
        pass

    def reset(self) -> None:
        self._call("reset")

    def close(self) -> None:
        try:
            self._call("close")
        finally:
            self._stop()

    def _stop(self) -> None:
        self.connection.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
