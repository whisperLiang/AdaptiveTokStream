"""Lossless transport representation for PHT2 LD_MASK (eight layers) P units.

The first prefix contains two entropy records. All other record boundaries
already appear in UNIT. DATA protects the entropy bytes in transit. A checksum
binds the reconstructed header to the split point and the entire prefix table.
The native decoder only sees the original checked PHT2 format.
"""

from __future__ import annotations

from dataclasses import replace
from struct import Struct
from zlib import crc32

from .contracts import EncodedUnit, PrefixPoint, UnitDescriptor

_HEADER = Struct(">4s8sIIIHHBBBB")
_RECORD = Struct(">II")
_CRC = Struct(">I")
_INDEX = Struct(">9I")
_PREFIX = Struct(">8sBII")  # model, mode/reset, first record size, index checksum
LD_OVERHEAD = _PREFIX.size
_HEADER_SIZE = _HEADER.size + _CRC.size


def native_overhead(stage: int) -> int:
    return _HEADER_SIZE + (stage + 1) * _RECORD.size if stage else 0


def _header(d: UnitDescriptor, model: bytes, flags: int) -> bytes:
    if (
        d.codec.backend != "pht_ld"
        or d.full_stage != 8
        or d.valid_frames != 1
        or d.dependency is None
        or d.qp is None
        or d.reference_version is None
        or flags & 0x7F != 4
    ):
        raise ValueError("expected a PHT2 LD_MASK P unit")
    raw = _HEADER.pack(
        b"PHT2",
        model,
        d.unit_id,
        d.dependency.unit_id,
        d.reference_version,
        d.height,
        d.width,
        d.qp,
        1,
        flags,
        d.reference_stage,
    )
    return raw + _CRC.pack(crc32(raw))


def _checksum(header: bytes, split: int, d: UnitDescriptor) -> int:
    return crc32(_INDEX.pack(split, *(p.end_offset for p in d.prefixes)), crc32(header))


def _check_size(n: int) -> None:
    if not 4 <= n <= 16 * 1024**2:
        raise ValueError("invalid LD entropy record size")


def compact_unit(unit: EncodedUnit) -> EncodedUnit:
    d, raw = unit.descriptor, unit.payload
    if d.compact_ld or len(raw) < _HEADER_SIZE:
        raise ValueError("invalid native LD unit")
    _, model, *_, flags, _ = _HEADER.unpack_from(raw)
    header = _header(d, model, flags)
    if raw[:_HEADER_SIZE] != header:
        raise ValueError("native LD header disagrees with UNIT")
    parts = []
    points = []
    cursor = _HEADER_SIZE
    end = LD_OVERHEAD
    for i in range(d.full_stage + 1):
        if cursor + _RECORD.size > len(raw):
            raise ValueError("missing LD entropy record")
        n, expected = _RECORD.unpack_from(raw, cursor)
        _check_size(n)
        cursor += _RECORD.size
        data = raw[cursor : cursor + n]
        if len(data) != n or crc32(data, i + 1) != expected:
            raise ValueError("invalid LD entropy record checksum")
        parts.append(data)
        cursor += n
        end += n
        if i:
            if cursor != d.end_offset(i) or d.container_bytes(i) != native_overhead(i):
                raise ValueError("LD record boundary disagrees with UNIT")
            points.append(PrefixPoint(i, end, LD_OVERHEAD))
    packed = replace(d, prefixes=tuple(points), compact_ld=True)
    split = len(parts[0])
    meta = _PREFIX.pack(model, flags, split, _checksum(header, split, packed))
    return EncodedUnit(packed, meta + b"".join(parts))


def native_fragment(
    d: UnitDescriptor, offset: int, payload: bytes, stage: int
) -> tuple[UnitDescriptor, int, bytes]:
    """Restore one or several whole stages, including nonzero-offset enhancements."""
    first = d.stage_for_bytes(offset)
    if (
        not d.compact_ld
        or d.end_offset(first) != offset
        or not 1 <= stage <= d.full_stage or first > stage
        or offset + len(payload) != d.end_offset(stage)
    ):
        raise ValueError("invalid compact LD fragment boundary")
    points = []
    for p in d.prefixes:
        if p.container_bytes != LD_OVERHEAD:
            raise ValueError("invalid compact LD overhead")
        overhead = native_overhead(p.stage)
        points.append(PrefixPoint(p.stage, p.end_offset - LD_OVERHEAD + overhead, overhead))
    native = replace(d, prefixes=tuple(points), compact_ld=False)
    out = bytearray()
    start = offset
    ends = []
    if not first:
        if len(payload) < LD_OVERHEAD:
            raise ValueError("truncated compact LD prefix")
        model, flags, split, checksum = _PREFIX.unpack_from(payload)
        header = _header(d, model, flags)
        if _checksum(header, split, d) != checksum:
            raise ValueError("invalid compact LD header or index")
        out.extend(header)
        start = LD_OVERHEAD
        ends.append(start + split)
    ends.extend(d.end_offset(k) for k in range(first + 1, stage + 1))
    for index, end in enumerate(ends, first + 2 if first else 1):
        _check_size(end - start)
        data = payload[start - offset : end - offset]
        if len(data) != end - start:
            raise ValueError("truncated LD entropy record")
        out.extend(_RECORD.pack(len(data), crc32(data, index)))
        out.extend(data)
        start = end
    return native, native.end_offset(first), bytes(out)
