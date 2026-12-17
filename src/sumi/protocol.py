"""Versioned session metadata, progressive byte ranges, and compact feedback."""

import json
import struct
import zlib
from dataclasses import asdict, dataclass
from fractions import Fraction

from .backends.contracts import (
    MAX_FRAMES,
    MAX_ID,
    MAX_STAGE,
    MAX_UNIT_BYTES,
    CodecCapabilities,
    CodecIdentity,
    PrefixPoint,
    ReferenceDependency,
    UnitDescriptor,
    require_int,
)
from .backends.ld_wire import LD_OVERHEAD
from .transport import frame_message

HELLO, UNIT, DATA, ACK, STATUS, RECOVER, EOS = (b"H", b"U", b"D", b"A", b"S", b"R", b"E")
VERSION = 2
DATA_LIMIT = 65_536
_FRAME_BYTES = 5
_PACKET = struct.Struct(">4sBIIIIBI")
DATA_HEADER_BYTES = _PACKET.size
_UNIT = struct.Struct(">IIBBBBII")
_PREFIX = struct.Struct(">II")
_COMPACT_PREFIX = struct.Struct(">HB")
_LD_DELTA = struct.Struct(">H")
_LD_FLAG = 0x40  # outside the legal stage count (1..32)
_TIME = struct.Struct(">q")
_U32 = struct.Struct(">I")
_NONE = 2**32 - 1
_ACK = struct.Struct(">IIBB")
_STATUS = struct.Struct(">IIIIdQ")
MAX_TIMELINE = 1_000_000


@dataclass(frozen=True, slots=True)
class Hello:
    stream_id: int
    codec: CodecIdentity
    capabilities: CodecCapabilities
    width: int
    height: int
    fps: Fraction
    pts_us: tuple[int, ...]
    mode: str
    delay_ms: int

    def __post_init__(self) -> None:
        from itertools import pairwise

        require_int(self.stream_id, 0, 2**32 - 1, "stream ID")
        require_int(self.width, 1, 8192, "width")
        require_int(self.height, 1, 8192, "height")
        require_int(self.delay_ms, 1, 120_000, "playback delay")
        if self.mode not in ("vod", "live") or not 0 < self.fps <= 1000:
            raise ValueError("invalid playback mode or FPS")
        require_int(len(self.pts_us), 1, MAX_TIMELINE, "frame timeline length")
        if any(a >= b for a, b in pairwise(self.pts_us)):
            raise ValueError("HELLO PTS must strictly increase")
        for pts in (self.pts_us[0], self.pts_us[-1]):
            require_int(pts, -(2**63), 2**63 - 1, "PTS")

    def check_unit(self, d: UnitDescriptor) -> None:
        end = d.frame_ids[-1] + 1
        if (d.width, d.height, d.codec) != (self.width, self.height, self.codec):
            raise ValueError("UNIT disagrees with HELLO geometry or codec")
        if end > len(self.pts_us) or d.pts_us != self.pts_us[d.frame_ids[0]:end]:
            raise ValueError("UNIT frame timeline differs from HELLO")
        self.capabilities.check_unit(d)


def write_hello(hello: Hello) -> bytes:
    meta = asdict(hello)
    del meta["pts_us"]
    if (hello.capabilities.intra_frames_per_unit, hello.capabilities.intra_layers) == (1, 1):
        meta["capabilities"].pop("intra_frames_per_unit", None)
        meta["capabilities"].pop("intra_layers", None)
    meta["fps"] = str(hello.fps)
    meta["version"] = VERSION
    document = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    timeline = struct.pack(f">{len(hello.pts_us)}q", *hello.pts_us)
    return frame_message(HELLO, _U32.pack(len(document)) + document + timeline)


def read_hello(raw: bytes) -> Hello:
    if len(raw) < _U32.size:
        raise ValueError("truncated HELLO")
    length = _U32.unpack_from(raw)[0]
    start = _U32.size + length
    if length > 8192 or start >= len(raw) or (len(raw) - start) % _TIME.size:
        raise ValueError("invalid HELLO metadata or timeline length")
    count = (len(raw) - start) // _TIME.size
    require_int(count, 1, MAX_TIMELINE, "frame timeline length")
    try:
        meta = json.loads(raw[_U32.size:start])
        if meta.pop("version") != VERSION:
            raise ValueError("unsupported protocol version")
        identity = meta.pop("codec")
        capability = meta.pop("capabilities")
        identity["weights_sha256"] = tuple(identity["weights_sha256"])
        capability["qp_candidates"] = tuple(capability["qp_candidates"])
        meta["fps"] = Fraction(meta["fps"])
        return Hello(codec=CodecIdentity(**identity), capabilities=CodecCapabilities(**capability),
                     pts_us=struct.unpack_from(f">{count}q", raw, start), **meta)
    except (AttributeError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("invalid HELLO fields") from exc


def write_unit(d: UnitDescriptor) -> bytes:
    prev = 0
    deltas: list[tuple[int, int]] = []
    compact = len(d.prefixes) > 1
    for r in d.prefixes:
        delta = r.end_offset - prev
        if not (1 <= delta <= 65535 and 0 <= r.container_bytes <= 255):
            compact = False
            break
        deltas.append((delta, r.container_bytes))
        prev = r.end_offset
    stages_field = d.full_stage | (0x80 if compact else 0) | (_LD_FLAG if d.compact_ld else 0)
    header = _UNIT.pack(d.unit_id, d.frame_ids[0], d.valid_frames, stages_field,
                        255 if d.qp is None else d.qp, d.reference_stage,
                        _NONE if d.reference_version is None else d.reference_version,
                        _NONE if d.dependency is None else d.dependency.unit_id)
    if d.compact_ld:
        if any(p.container_bytes != LD_OVERHEAD for p in d.prefixes):
            raise ValueError("invalid compact LD index")
        table = _LD_DELTA if compact else _U32
        return frame_message(UNIT, header + b"".join(
            table.pack(p.end_offset - d.end_offset(p.stage - 1)) for p in d.prefixes
        ))
    body = (
        b"".join(_COMPACT_PREFIX.pack(delta, overhead) for delta, overhead in deltas)
        if compact
        else b"".join(_PREFIX.pack(r.end_offset, r.container_bytes) for r in d.prefixes)
    )
    return frame_message(UNIT, header + body)


def read_unit(raw: bytes, hello: Hello) -> UnitDescriptor:
    if len(raw) < _UNIT.size:
        raise ValueError("truncated UNIT")
    unit_id, first, count, stages_raw, qp, reference_stage, version, parent = _UNIT.unpack_from(raw)
    compact = bool(stages_raw & 0x80)
    compact_ld = bool(stages_raw & _LD_FLAG)
    stages = stages_raw & 0x3F
    require_int(count, 1, MAX_FRAMES, "unit frames")
    require_int(stages, 1, MAX_STAGE, "unit prefixes")
    entry_size = _COMPACT_PREFIX.size if compact else _PREFIX.size
    if compact_ld:
        if hello.mode != "live" or hello.codec.backend != "pht_ld" or stages != 8:
            raise ValueError("unexpected compact LD unit")
        entry_size = _LD_DELTA.size if compact else _U32.size
    if first + count > len(hello.pts_us) or len(raw) != _UNIT.size + stages * entry_size:
        raise ValueError("invalid UNIT frame count or prefix table length")
    dependency = None if parent == _NONE else ReferenceDependency(parent, version)
    if compact_ld:
        table = _LD_DELTA if compact else _U32
        end = 0
        entries = []
        for index, (delta,) in enumerate(table.iter_unpack(raw[_UNIT.size:]), 1):
            if delta < (LD_OVERHEAD + 8 if index == 1 else 4):
                raise ValueError("invalid compact LD entropy record")
            end += delta
            entries.append(PrefixPoint(index, end, LD_OVERHEAD))
        points = tuple(entries)
    elif compact:
        points_list: list[PrefixPoint] = []
        end = 0
        for stage, (delta, overhead) in enumerate(_COMPACT_PREFIX.iter_unpack(raw[_UNIT.size:]), 1):
            if delta == 0:
                raise ValueError("invalid zero compact prefix delta")
            end += delta
            points_list.append(PrefixPoint(stage, end, overhead))
        points = tuple(points_list)
    else:
        points = tuple(PrefixPoint(stage, end, overhead) for stage, (end, overhead) in
                       enumerate(_PREFIX.iter_unpack(raw[_UNIT.size:]), 1))
    d = UnitDescriptor(unit_id, tuple(range(first, first + count)), hello.pts_us[first:first + count],
                       hello.width, hello.height, hello.codec, points, None if qp == 255 else qp,
                       None if version == _NONE else version, reference_stage, parent == _NONE,
                       dependency, compact_ld=compact_ld)
    hello.check_unit(d)
    return d


@dataclass(frozen=True, slots=True)
class ProgressivePacket:
    stream_id: int
    unit_id: int
    byte_offset: int
    payload: bytes
    flags: int = 0

    def _header(self, crc: int) -> bytes:
        require_int(self.stream_id, 0, 2**32 - 1, "stream ID")
        require_int(self.unit_id, 0, MAX_ID, "unit ID")
        require_int(len(self.payload), 1, DATA_LIMIT, "DATA payload length")
        require_int(self.byte_offset, 0, MAX_UNIT_BYTES - len(self.payload), "byte offset")
        require_int(self.flags, 0, 0, "DATA flags")
        return _PACKET.pack(b"SUMP", VERSION, self.stream_id, self.unit_id, self.byte_offset,
                            len(self.payload), self.flags, crc)

    def serialize(self) -> bytes:
        header = self._header(0)
        checksum = zlib.crc32(self.payload, zlib.crc32(header))
        return header[:-4] + _U32.pack(checksum) + self.payload

    @classmethod
    def deserialize(cls, raw: bytes) -> "ProgressivePacket":
        if len(raw) < _PACKET.size:
            raise ValueError("truncated DATA header")
        magic, version, stream, unit, offset, length, flags, checksum = _PACKET.unpack_from(raw)
        if magic != b"SUMP" or version != VERSION or length != len(raw) - _PACKET.size:
            raise ValueError("DATA magic, version or length mismatch")
        packet = cls(stream, unit, offset, raw[_PACKET.size:], flags)
        if zlib.crc32(packet.payload, zlib.crc32(packet._header(0))) != checksum:
            raise ValueError("DATA checksum mismatch")
        return packet


def data_frames(stream_id: int, unit_id: int, offset: int, data: bytes):
    for start in range(0, len(data), DATA_LIMIT):
        packet = ProgressivePacket(stream_id, unit_id, offset + start, data[start:start + DATA_LIMIT])
        yield frame_message(DATA, packet.serialize())


def data_wire_bytes(payload_size: int) -> int:
    require_int(payload_size, 0, MAX_UNIT_BYTES, "delta length")
    packets = (payload_size + DATA_LIMIT - 1) // DATA_LIMIT
    return payload_size + packets * (_PACKET.size + _FRAME_BYTES)


@dataclass(frozen=True, slots=True)
class Ack:
    unit_id: int
    offset: int
    decoded_stage: int
    reference_committed: bool

    def __post_init__(self) -> None:
        require_int(self.unit_id, 0, MAX_ID, "ACK unit ID")
        require_int(self.offset, 0, MAX_UNIT_BYTES, "ACK cumulative offset")
        require_int(self.decoded_stage, 0, MAX_STAGE, "ACK stage")
        if type(self.reference_committed) is not bool:
            raise ValueError("invalid ACK reference flag")


def write_ack(records: tuple[Ack, ...]) -> bytes:
    return frame_message(ACK, b"".join(
        _ACK.pack(a.unit_id, a.offset, a.decoded_stage, int(a.reference_committed)) for a in records
    ))


def read_ack(raw: bytes) -> tuple[Ack, ...]:
    if not raw or len(raw) % _ACK.size or len(raw) > _ACK.size * 1024:
        raise ValueError("invalid cumulative ACK length")
    if any(flags not in (0, 1) for *_, flags in _ACK.iter_unpack(raw)):
        raise ValueError("invalid cumulative ACK flags")
    return tuple(Ack(unit, offset, stage, bool(flags)) for unit, offset, stage, flags in
                 _ACK.iter_unpack(raw))


@dataclass(frozen=True, slots=True)
class Status:
    reserved_bytes: int
    decode_us: int
    goodput_bytes_per_second: float
    playback_frame: int = 0
    stall_us: int = 0
    retired_through: int = -1


def write_status(status: Status) -> bytes:
    return frame_message(STATUS, _STATUS.pack(status.reserved_bytes, status.decode_us, status.playback_frame,
                                               _NONE if status.retired_through == -1 else status.retired_through,
                                               status.goodput_bytes_per_second, status.stall_us))


def read_status(raw: bytes) -> Status:
    from math import isfinite

    if len(raw) != _STATUS.size:
        raise ValueError("invalid STATUS size")
    occupied, cost, playback, retired, goodput, stall = _STATUS.unpack(raw)
    status = Status(occupied, cost, goodput, playback, stall, -1 if retired == _NONE else retired)
    if not isfinite(status.goodput_bytes_per_second) or status.goodput_bytes_per_second < 0:
        raise ValueError("invalid STATUS goodput")
    return status


def write_recover(unit_id: int) -> bytes:
    require_int(unit_id, 0, MAX_ID, "missing reference ID")
    return frame_message(RECOVER, _U32.pack(unit_id))


def read_recover(raw: bytes) -> int:
    if len(raw) != _U32.size:
        raise ValueError("invalid RECOVER length")
    return _U32.unpack(raw)[0]
