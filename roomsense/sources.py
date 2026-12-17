"""CSI sources: one interface, three implementations.

The pipeline does not care where frames come from:

- ``SimulatorSource``  - synthetic labelled scenarios (works today)
- ``ReplaySource``     - recorded frames from a .npz file (regression tests,
                         demo data, and later: real captures from hardware)
- ``UDPSource``        - live ESP32-S3 nodes streaming the binary frame
                         format in ``roomsense.frames`` (hardware roadmap;
                         wired and unit-tested, awaiting boards)
"""

from __future__ import annotations

import socket
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .frames import CSIFrame, decode_frame
from .simulator import CSISimulator, LabelledStream, Scenario


class SimulatorSource:
    def __init__(self, scenario: Scenario, seed: int = 0):
        self.stream: LabelledStream = CSISimulator(seed=seed).run(scenario)

    def frames(self) -> Iterator[CSIFrame]:
        merged = [f for room in self.stream.frames.values() for f in room]
        yield from sorted(merged, key=lambda f: (f.timestamp, f.node_id))


def save_recording(path: str | Path, stream: LabelledStream) -> None:
    """Persist a labelled stream (simulated or, later, captured) as .npz."""
    payload: dict[str, np.ndarray] = {
        "sample_rate_hz": np.array([stream.sample_rate_hz]),
        "rooms": np.array(sorted(stream.frames.keys())),
    }
    for room, frames in stream.frames.items():
        payload[f"{room}__timestamps"] = np.array([f.timestamp for f in frames])
        payload[f"{room}__channel"] = np.array([f.channel for f in frames])
        payload[f"{room}__occupied"] = stream.occupied[room]
        payload[f"{room}__breathing_bpm"] = stream.breathing_bpm[room]
    np.savez_compressed(path, **payload)


class ReplaySource:
    def __init__(self, path: str | Path):
        data = np.load(path, allow_pickle=False)
        self.sample_rate_hz = float(data["sample_rate_hz"][0])
        self._frames: list[CSIFrame] = []
        for room in data["rooms"]:
            room = str(room)
            timestamps = data[f"{room}__timestamps"]
            channels = data[f"{room}__channel"]
            self._frames.extend(
                CSIFrame(node_id=room, timestamp=float(ts), channel=ch)
                for ts, ch in zip(timestamps, channels)
            )
        self._frames.sort(key=lambda f: (f.timestamp, f.node_id))

    def frames(self) -> Iterator[CSIFrame]:
        yield from self._frames


class UDPSource:
    """Live frames from ESP32-S3 nodes. One UDP datagram = one frame.

    Firmware contract: send ``roomsense.frames.encode_frame`` payloads to
    this host/port at the configured sample rate, node_id = room name.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 5005, timeout_s: float = 5.0):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s

    def frames(self, max_frames: int | None = None) -> Iterator[CSIFrame]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self.host, self.port))
        sock.settimeout(self.timeout_s)
        count = 0
        try:
            while max_frames is None or count < max_frames:
                try:
                    data, _ = sock.recvfrom(65535)
                except socket.timeout:
                    return
                try:
                    yield decode_frame(data)
                    count += 1
                except ValueError:
                    continue  # ignore foreign datagrams on the port
        finally:
            sock.close()
