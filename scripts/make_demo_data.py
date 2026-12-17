"""Generate web/demo-data.js: recorded scenario replays for the static demo.

The demo page is fully self-contained (no backend, no key) — it replays
pipeline output computed here from the simulator. Every scenario below is
run through the real PresencePipeline; nothing is hand-faked. The eval
scorecard embedded in the payload is likewise a fresh run of the eval
harness (seeds 0-2), so the page can never drift from the measured numbers.

Regenerate after pipeline changes:  python scripts/make_demo_data.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from roomsense.evals import run_evals
from roomsense.pipeline import PresencePipeline
from roomsense.simulator import EMPTY, MOVING, STILL, RoomScenario, Scenario, Segment
from roomsense.sources import SimulatorSource

DOWNSAMPLE = 8  # 20 Hz -> 2.5 Hz for the browser (keeps the file small)
CALIBRATION_S = 15.0  # every scenario starts empty so the pipeline calibrates


def _room(name, segments, interference=0.0):
    return RoomScenario(
        room=name,
        segments=[Segment(CALIBRATION_S, EMPTY), *segments],
        interference=interference,
    )


# Demo scenarios always cover lounge + bedroom (the two sensed rooms in the
# demo plan / cards / layout editor) and run 120 s each.
DEMO_SCENARIOS = [
    {
        "id": "enter_sit_leave",
        "title": "Enter, sit, leave",
        "description": "A person enters the lounge, sits down (breathing "
                       "tracked), then leaves. The bedroom node only hears "
                       "neighbour interference through the wall.",
        "scenario": Scenario(
            name="enter_sit_leave",
            rooms=[
                _room("lounge", [Segment(15, MOVING),
                                 Segment(60, STILL, breathing_bpm=16),
                                 Segment(30, EMPTY)]),
                _room("bedroom", [Segment(105, EMPTY)], interference=0.35),
            ],
        ),
    },
    {
        "id": "two_people",
        "title": "Two rooms, two people",
        "description": "One person settles in the lounge while a second "
                       "enters the bedroom and sits on the bed — both rooms "
                       "occupied, breathing tracked independently.",
        "scenario": Scenario(
            name="two_people",
            rooms=[
                _room("lounge", [Segment(20, MOVING),
                                 Segment(50, STILL, breathing_bpm=15),
                                 Segment(35, EMPTY)]),
                _room("bedroom", [Segment(25, EMPTY),
                                  Segment(15, MOVING),
                                  Segment(45, STILL, breathing_bpm=12),
                                  Segment(20, EMPTY)]),
            ],
        ),
    },
    {
        "id": "brief_visit",
        "title": "Brief visit",
        "description": "Two short walk-throughs of the lounge. Watch the "
                       "state machine's hold time: it deliberately keeps "
                       "'occupied' briefly after each exit (exit lag).",
        "scenario": Scenario(
            name="brief_visit",
            rooms=[
                _room("lounge", [Segment(8, MOVING), Segment(37, EMPTY),
                                 Segment(8, MOVING), Segment(52, EMPTY)]),
                _room("bedroom", [Segment(105, EMPTY)], interference=0.25),
            ],
        ),
    },
    {
        "id": "empty_neighbour",
        "title": "Empty house, neighbour interference",
        "description": "Nobody home. Both nodes hear attenuated motion "
                       "bursts from next door — the false-positive test. "
                       "Presence should stay empty throughout.",
        "scenario": Scenario(
            name="empty_neighbour",
            rooms=[
                _room("lounge", [Segment(105, EMPTY)], interference=0.35),
                _room("bedroom", [Segment(105, EMPTY)], interference=0.6),
            ],
        ),
    },
    {
        "id": "sit_and_breathe",
        "title": "Sit and breathe",
        "description": "A person sits still in the bedroom breathing at "
                       "12 bpm. The hard case PIR sensors miss: no motion, "
                       "just baseline deviation plus the breathing FFT.",
        "scenario": Scenario(
            name="sit_and_breathe",
            rooms=[
                _room("lounge", [Segment(105, EMPTY)], interference=0.2),
                _room("bedroom", [Segment(10, MOVING),
                                  Segment(70, STILL, breathing_bpm=12),
                                  Segment(25, EMPTY)]),
            ],
        ),
    },
]


def run_scenario(scenario: Scenario, seed: int = 0) -> dict:
    """Run one scenario through the pipeline; return downsampled series."""
    source = SimulatorSource(scenario, seed=seed)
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
    return series


def eval_payload(seeds=(0, 1, 2)) -> dict:
    results = run_evals(list(seeds))
    return {
        "seeds": list(seeds),
        "meanAccuracy": round(float(np.mean([r.accuracy for r in results])), 4),
        "rows": [
            {
                "name": r.name,
                "accuracy": round(r.accuracy, 4),
                "falsePositiveRate": round(r.false_positive_rate, 4),
                "latencyS": (round(float(np.mean(r.latencies_s)), 2)
                             if r.latencies_s else None),
                "breathingMaeBpm": (round(r.breathing_mae_bpm, 2)
                                    if r.breathing_mae_bpm is not None else None),
            }
            for r in results
        ],
    }


def main() -> None:
    scenarios = []
    for entry in DEMO_SCENARIOS:
        scenarios.append({
            "id": entry["id"],
            "title": entry["title"],
            "description": entry["description"],
            "rooms": run_scenario(entry["scenario"], seed=0),
        })
        print(f"  {entry['id']}: done")
    payload = {
        "note": "Simulator replays — synthetic data, no hardware involved.",
        "defaultScenario": "enter_sit_leave",
        "scenarios": scenarios,
        "evals": eval_payload(),
    }
    out = Path(__file__).resolve().parents[1] / "web" / "demo-data.js"
    out.write_text("window.ROOMSENSE_DEMO = " + json.dumps(payload) + ";\n")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
