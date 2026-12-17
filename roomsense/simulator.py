"""Physics-plausible WiFi CSI simulator.

Real CSI is the sum of many propagation paths (direct, wall/furniture
reflections). A person perturbs some of those paths: walking changes
path lengths continuously (large, frequency-selective amplitude/phase
swings), while a seated person mostly adds a static offset plus a small
periodic modulation from chest movement while breathing.

This simulator reproduces those *statistical* effects so the presence
pipeline, evals and demo can be built and measured before any ESP32
hardware exists. It is NOT a validated model of any real room, and
numbers measured against it are simulator results only — see the
"Honest limitations" section of the README.

Everything is seeded and deterministic: same seed, same stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .frames import CSIFrame

EMPTY = "empty"
MOVING = "moving"
STILL = "still"


@dataclass
class Segment:
    """One labelled stretch of a scenario timeline."""

    duration_s: float
    activity: str = EMPTY  # EMPTY | MOVING | STILL
    breathing_bpm: float = 15.0  # used when activity == STILL


@dataclass
class RoomScenario:
    """Timeline for one room/node. Starts empty so the pipeline can calibrate."""

    room: str
    segments: list[Segment]
    interference: float = 0.0  # 0..1 neighbour-activity leakage into this node


@dataclass
class Scenario:
    name: str
    rooms: list[RoomScenario]
    sample_rate_hz: float = 20.0
    n_subcarriers: int = 56

    @property
    def duration_s(self) -> float:
        return max(sum(s.duration_s for s in r.segments) for r in self.rooms)


@dataclass
class LabelledStream:
    """Frames plus per-frame ground truth, per room."""

    frames: dict[str, list[CSIFrame]]
    occupied: dict[str, np.ndarray]  # bool per frame
    activity: dict[str, list[str]]
    breathing_bpm: dict[str, np.ndarray]  # 0 when not still
    sample_rate_hz: float


class CSISimulator:
    def __init__(self, seed: int = 0, noise_std: float = 0.012):
        self.seed = seed
        self.noise_std = noise_std

    def run(self, scenario: Scenario) -> LabelledStream:
        rng = np.random.default_rng(self.seed)
        frames: dict[str, list[CSIFrame]] = {}
        occupied: dict[str, np.ndarray] = {}
        activity: dict[str, list[str]] = {}
        breathing: dict[str, np.ndarray] = {}

        for room in scenario.rooms:
            stream = self._run_room(rng, scenario, room)
            frames[room.room] = stream[0]
            occupied[room.room] = stream[1]
            activity[room.room] = stream[2]
            breathing[room.room] = stream[3]

        return LabelledStream(
            frames=frames,
            occupied=occupied,
            activity=activity,
            breathing_bpm=breathing,
            sample_rate_hz=scenario.sample_rate_hz,
        )

    # -- internals -----------------------------------------------------

    def _baseline_channel(self, rng: np.random.Generator, k: int) -> np.ndarray:
        """Static multipath channel: a few dominant paths + diffuse tail."""
        freqs = np.linspace(0, 1, k)
        channel = np.zeros(k, dtype=complex)
        for _ in range(6):
            delay = rng.uniform(0, 6)  # path delay in arbitrary units
            gain = rng.uniform(0.15, 0.6) * np.exp(1j * rng.uniform(0, 2 * np.pi))
            channel += gain * np.exp(-2j * np.pi * delay * freqs)
        channel += 0.05 * (rng.standard_normal(k) + 1j * rng.standard_normal(k))
        return channel

    def _run_room(self, rng, scenario: Scenario, room: RoomScenario):
        fs = scenario.sample_rate_hz
        k = scenario.n_subcarriers
        total_s = sum(s.duration_s for s in room.segments)
        n = int(round(total_s * fs))
        t = np.arange(n) / fs

        baseline = self._baseline_channel(rng, k)
        # Subcarriers the body couples to most strongly (Fresnel-ish subset).
        body_weight = np.exp(-0.5 * ((np.linspace(0, 1, k) - rng.uniform(0.3, 0.7)) / 0.28) ** 2)
        body_offset = (rng.standard_normal(k) + 1j * rng.standard_normal(k)) * 0.16 * body_weight

        labels = np.full(n, EMPTY, dtype=object)
        bpm = np.zeros(n)
        cursor = 0
        for seg in room.segments:
            count = int(round(seg.duration_s * fs))
            labels[cursor : cursor + count] = seg.activity
            if seg.activity == STILL:
                bpm[cursor : cursor + count] = seg.breathing_bpm
            cursor += count

        channel = np.tile(baseline, (n, 1)).astype(complex)

        # Moving person: smooth random-walk perturbation, frequency selective.
        moving = labels == MOVING
        if moving.any():
            steps = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
            walk = np.cumsum(steps, axis=0)
            # Smooth over ~0.4 s so it looks like body motion, not white noise.
            kernel = np.ones(int(0.4 * fs)) / int(0.4 * fs)
            for j in range(k):
                walk[:, j] = np.convolve(walk[:, j], kernel, mode="same")
            walk /= (np.std(walk) + 1e-9)
            channel[moving] += 1.1 * body_weight * walk[moving]

        # Still person: static body offset + breathing modulation.
        still = labels == STILL
        if still.any():
            channel[still] += body_offset
            # Breathing phase must be continuous; integrate instantaneous rate.
            phase = 2 * np.pi * np.cumsum(np.where(still, bpm, 0.0) / 60.0) / fs
            breath = 0.045 * body_weight * np.sin(phase)[:, None]
            channel[still] += breath[still] * np.exp(1j * np.angle(body_offset))

        # Neighbour interference: attenuated motion bursts through a wall.
        if room.interference > 0:
            burst = np.zeros(n)
            pos = int(5 * fs)
            while pos < n - int(3 * fs):
                length = int(rng.uniform(2, 5) * fs)
                burst[pos : pos + length] = 1.0
                pos += length + int(rng.uniform(6, 14) * fs)
            steps = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
            walk = np.cumsum(steps, axis=0)
            kernel = np.ones(int(0.4 * fs)) / int(0.4 * fs)
            for j in range(k):
                walk[:, j] = np.convolve(walk[:, j], kernel, mode="same")
            walk /= (np.std(walk) + 1e-9)
            channel += (room.interference * 0.10 * body_weight * burst[:, None]) * walk

        # Slow environmental drift (temperature, doors) + receiver noise.
        drift = 0.01 * np.sin(2 * np.pi * t / 240.0)[:, None] * body_weight
        channel += drift
        channel += self.noise_std * (
            rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
        )

        frames = [
            CSIFrame(node_id=room.room, timestamp=float(t[i]), channel=channel[i].copy())
            for i in range(n)
        ]
        return frames, labels != EMPTY, list(labels), bpm
