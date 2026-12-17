"""CSI frame type and the on-the-wire binary format.

One frame is one CSI snapshot from one sensing node: per-subcarrier
complex channel values sampled at a fixed rate (20 Hz by default).

The binary format is deliberately small and documented so ESP32-S3
firmware (e.g. a RuView-style CSI node) can stream frames over UDP to
``roomsense.sources.UDPSource`` without any other coupling:

    offset  size  field
    0       4     magic b"RSN1"
    4       1     node_id length (bytes, UTF-8)
    5       n     node_id
    5+n     8     timestamp, float64 seconds (little-endian)
    13+n    2     subcarrier count, uint16
    15+n    4*k   interleaved float32 I/Q pairs (real, imag) per subcarrier
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"RSN1"


@dataclass(frozen=True)
class CSIFrame:
    node_id: str
    timestamp: float  # seconds, monotonic within a stream
    channel: np.ndarray  # complex128, shape (n_subcarriers,)

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.channel)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.channel)


def encode_frame(frame: CSIFrame) -> bytes:
    node = frame.node_id.encode("utf-8")
    if len(node) > 255:
        raise ValueError("node_id too long for frame format")
    iq = np.empty(frame.channel.size * 2, dtype="<f4")
    iq[0::2] = frame.channel.real
    iq[1::2] = frame.channel.imag
    header = MAGIC + struct.pack("<B", len(node)) + node
    header += struct.pack("<dH", frame.timestamp, frame.channel.size)
    return header + iq.tobytes()


def decode_frame(data: bytes) -> CSIFrame:
    if len(data) < 5 or data[:4] != MAGIC:
        raise ValueError("not a roomsense CSI frame (bad magic)")
    node_len = data[4]
    offset = 5
    node_id = data[offset : offset + node_len].decode("utf-8")
    offset += node_len
    timestamp, count = struct.unpack_from("<dH", data, offset)
    offset += 10
    expected = offset + count * 8
    if len(data) < expected:
        raise ValueError(f"truncated frame: {len(data)} bytes, expected {expected}")
    iq = np.frombuffer(data[offset:expected], dtype="<f4").astype(np.float64)
    channel = iq[0::2] + 1j * iq[1::2]
    return CSIFrame(node_id=node_id, timestamp=timestamp, channel=channel)
