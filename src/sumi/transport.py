"""A single persistent TCP framing format and exact application-byte counters."""

import struct

MAX_MESSAGE = 16 * 1024 * 1024


def frame_message(kind, payload):
    if len(kind) != 1 or len(payload) + 1 > MAX_MESSAGE:
        raise ValueError("Invalid message type or length")
    return struct.pack(">I", len(payload) + 1) + kind + payload


class FrameReader:
    def __init__(self):
        self.buffer = bytearray()

    @property
    def pending_bytes(self):
        return len(self.buffer)

    def feed(self, data):
        self.buffer.extend(data)
        result = []
        while len(self.buffer) >= 4:
            length = struct.unpack_from(">I", self.buffer)[0]
            if not 1 <= length <= MAX_MESSAGE:
                raise ValueError("Invalid TCP message length")
            if len(self.buffer) < length + 4:
                break
            result.append((bytes(self.buffer[4:5]), bytes(self.buffer[5 : length + 4]), length + 4))
            del self.buffer[: length + 4]
        return result

    def finish(self):
        if self.buffer:
            raise ValueError("Truncated TCP message at EOF")
