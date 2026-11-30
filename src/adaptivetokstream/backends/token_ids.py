"""MSB-first AdapTok VQ IDs, with the canonical zero-padded final byte."""

from collections.abc import Iterable
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

_CODEBOOK = 8192
_WORD_SHIFTS = np.array([39, 26, 13, 0], dtype=np.uint64)
_FIRST_SHIFTS = np.arange(44, 0, -8, dtype=np.uint64)
_LAST_SHIFTS = np.arange(40, -1, -8, dtype=np.uint64)
_TOKEN_START = np.arange(8) * 13
_FIRST_BYTE = _TOKEN_START // 8
_RIGHT_SHIFT = (11 - _TOKEN_START % 8).astype(np.uint32)


def pack_ids(ids: NDArray[np.integer] | Iterable[int]) -> bytes:
    if not isinstance(ids, np.ndarray):
        ids = tuple(ids)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
            raise ValueError("token IDs must be integers")
        ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return b""
    if not np.issubdtype(ids.dtype, np.integer) or ids.ravel().min(axis=0) < 0 or ids.ravel().max(axis=0) >= _CODEBOOK:
        raise ValueError("token IDs must be in [0, 8192)")
    count = ids.size
    groups = np.zeros(((count + 7) // 8, 2, 4), dtype=np.uint64)
    groups.ravel()[:count] = ids.ravel()
    words = np.empty(groups.shape[:2], dtype=np.uint64)
    np.bitwise_or.reduce(groups << _WORD_SHIFTS, axis=2, out=words)
    left, right = words[:, 0], words[:, 1]
    result = np.empty((len(words), 13), dtype=np.uint8)
    result[:, :6] = left[:, None] >> _FIRST_SHIFTS
    result[:, 6] = (left << np.uint64(4)) | (right >> np.uint64(48))
    result[:, 7:] = right[:, None] >> _LAST_SHIFTS
    return result.tobytes()[:(count * 13 + 7) // 8]


def unpack_ids(payload: bytes, count: int) -> NDArray[np.uint16]:
    if type(count) is not int or count < 0 or len(payload) != (13 * count + 7) // 8:
        raise ValueError("invalid token count or payload length")
    padding = (-13 * count) % 8
    if padding and payload[-1] & ((1 << padding) - 1):
        raise ValueError("nonzero token padding")
    blocks = (count + 7) // 8
    source = np.zeros(blocks * 13, dtype=np.uint32)
    source[:len(payload)] = np.frombuffer(payload, dtype=np.uint8)
    padded = np.zeros((blocks, 14), dtype=np.uint32)
    padded[:, :13] = source.reshape(blocks, 13)
    lane = (padded[:, _FIRST_BYTE] << 16) | (padded[:, _FIRST_BYTE + 1] << 8)
    lane |= padded[:, _FIRST_BYTE + 2]
    return ((lane >> _RIGHT_SHIFT) & 8191).astype(np.uint16).ravel()[:count]
