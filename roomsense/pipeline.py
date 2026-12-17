"""Presence pipeline: CSI frames in, per-room presence state out.

Design notes (the honest version):

- Motion is easy: a walking person makes per-subcarrier amplitude swing
  far above the empty-room noise floor.
- A *still* person is the hard case PIR sensors get wrong. Here it is
  detected as a sustained deviation of the mean amplitude vector from
  the calibrated empty-room baseline, plus breathing modulation.
- Breathing rate comes from an FFT peak in the 0.1-0.5 Hz band over a
  long window, only reported while the room reads still-occupied.
- A state machine with hysteresis and hold times turns noisy per-window
  scores into stable occupied/empty transitions. Detection latency and
  false positives are measured by the eval harness, not asserted here.

numpy only, so it runs on a laptop, a Pi, or in CI unchanged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .frames import CSIFrame


@dataclass
class RoomState:
    room: str
    occupied: bool = False
    activity: str = "empty"  # empty | moving | still
    motion_score: float = 0.0
    deviation_score: float = 0.0
    breathing_bpm: float | None = None
    since_s: float = 0.0  # timestamp of last occupied/empty transition


@dataclass
class PipelineConfig:
    sample_rate_hz: float = 20.0
    calibration_s: float = 10.0  # initial empty-room baseline window
    window_s: float = 1.5  # feature window
    motion_on: float = 0.024  # amplitude-std threshold: definitely moving
    motion_off: float = 0.02
    deviation_on: float = 0.05  # baseline-deviation threshold: still person
    deviation_off: float = 0.03
    hold_s: float = 1.5  # keep "occupied" this long after scores drop
    breathing_window_s: float = 30.0


class _RoomTracker:
    def __init__(self, room: str, cfg: PipelineConfig):
        self.room = room
        self.cfg = cfg
        self.state = RoomState(room=room)
        self._calibration: list[np.ndarray] = []
        self.baseline: np.ndarray | None = None
        self._window: deque[np.ndarray] = deque(
            maxlen=int(cfg.window_s * cfg.sample_rate_hz)
        )
        self._breath_buffer: deque[float] = deque(
            maxlen=int(cfg.breathing_window_s * cfg.sample_rate_hz)
        )
        self._last_evidence_s = -1e9
        self._calibrated_at: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.baseline is not None

    def update(self, frame: CSIFrame) -> RoomState:
        cfg = self.cfg
        amp = frame.amplitude
        t = frame.timestamp

        if not self.calibrated:
            self._calibration.append(amp)
            needed = int(cfg.calibration_s * cfg.sample_rate_hz)
            if len(self._calibration) >= needed:
                self.baseline = np.mean(self._calibration, axis=0)
                self._calibration = []
                self._calibrated_at = t
            return self.state

        self._window.append(amp)
        self._breath_buffer.append(float(np.mean(amp)))
        if len(self._window) < self._window.maxlen // 2:
            return self.state

        window = np.asarray(self._window)
        # Motion: temporal std of amplitude, averaged over subcarriers.
        motion = float(np.mean(np.std(window, axis=0)))
        # Still presence: mean amplitude vector vs empty-room baseline.
        deviation = float(np.mean(np.abs(np.mean(window, axis=0) - self.baseline)))

        st = self.state
        st.motion_score = motion
        st.deviation_score = deviation

        moving = motion > (cfg.motion_off if st.activity == "moving" else cfg.motion_on)
        present_still = deviation > (
            cfg.deviation_off if st.occupied else cfg.deviation_on
        )

        if moving or present_still:
            self._last_evidence_s = t
            if not st.occupied:
                st.occupied = True
                st.since_s = t
            st.activity = "moving" if moving else "still"
        elif st.occupied and (t - self._last_evidence_s) > cfg.hold_s:
            st.occupied = False
            st.activity = "empty"
            st.since_s = t
            st.breathing_bpm = None

        if st.occupied and st.activity == "still":
            st.breathing_bpm = self._estimate_breathing()
        elif st.activity == "moving":
            st.breathing_bpm = None

        return st

    def _estimate_breathing(self) -> float | None:
        cfg = self.cfg
        buf = np.asarray(self._breath_buffer, dtype=float)
        if len(buf) < int(15 * cfg.sample_rate_hz):
            return None
        # Detrend and window, then FFT peak in the breathing band.
        x = buf - np.linspace(buf[0], buf[-1], len(buf))
        x = x * np.hanning(len(x))
        spectrum = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(len(x), d=1.0 / cfg.sample_rate_hz)
        band = (freqs >= 0.1) & (freqs <= 0.5)
        if not band.any():
            return None
        peak = freqs[band][np.argmax(spectrum[band])]
        # Reject weak peaks: breathing must stand out from the band median.
        if spectrum[band].max() < 3.0 * (np.median(spectrum[band]) + 1e-12):
            return None
        return float(peak * 60.0)


class PresencePipeline:
    """Feed frames from any source; read per-room state."""

    def __init__(self, config: PipelineConfig | None = None):
        self.cfg = config or PipelineConfig()
        self._trackers: dict[str, _RoomTracker] = {}

    def update(self, frame: CSIFrame) -> RoomState:
        tracker = self._trackers.get(frame.node_id)
        if tracker is None:
            tracker = _RoomTracker(frame.node_id, self.cfg)
            self._trackers[frame.node_id] = tracker
        return tracker.update(frame)

    def state(self, room: str) -> RoomState | None:
        tracker = self._trackers.get(room)
        return tracker.state if tracker else None

    def states(self) -> dict[str, RoomState]:
        return {room: tr.state for room, tr in self._trackers.items()}

    def calibrated(self, room: str) -> bool:
        tracker = self._trackers.get(room)
        return bool(tracker and tracker.calibrated)
