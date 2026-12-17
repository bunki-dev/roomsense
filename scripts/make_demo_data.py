"""Generate web/demo-data.js: a recorded scenario replay for the static demo.

The demo page is fully self-contained (no backend, no key) — it replays
pipeline output computed here from the simulator. Regenerate after
pipeline changes:  python scripts/make_demo_data.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from roomsense.pipeline import PresencePipeline
from roomsense.scenarios import all_scenarios
from roomsense.sources import SimulatorSource

DOWNSAMPLE = 4  # 20 Hz -> 5 Hz for the browser


def main() -> None:
    scenario = next(s for s in all_scenarios() if s.name == "two_rooms_one_person")
    source = SimulatorSource(scenario, seed=0)
    pipeline = PresencePipeline()

    series: dict[str, dict[str, list]] = {}
    counters: dict[str, int] = {}
    for frame in source.frames():
        state = pipeline.update(frame)
        room = frame.node_id
        counters[room] = counters.get(room, 0) + 1
        if counters[room] % DOWNSAMPLE:
            continue
        s = series.setdefault(
            room,
            {"t": [], "occupied": [], "activity": [], "motion": [],
             "deviation": [], "breathing": [], "amp": []},
        )
        s["t"].append(round(frame.timestamp, 2))
        s["occupied"].append(bool(state.occupied))
        s["activity"].append(state.activity)
        s["motion"].append(round(state.motion_score, 4))
        s["deviation"].append(round(state.deviation_score, 4))
        s["breathing"].append(
            round(state.breathing_bpm, 1) if state.breathing_bpm else None
        )
        # A few subcarrier amplitudes for the trace visualisation.
        amp = frame.amplitude
        s["amp"].append([round(float(amp[i]), 3) for i in (8, 20, 32, 44)])

    payload = {
        "scenario": scenario.name,
        "note": "Simulator replay — synthetic data, no hardware involved.",
        "rooms": series,
    }
    out = Path(__file__).resolve().parents[1] / "web" / "demo-data.js"
    out.write_text("window.ROOMSENSE_DEMO = " + json.dumps(payload) + ";\n")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
