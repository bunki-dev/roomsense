"""Evaluation harness — the centrepiece.

Runs labelled scenarios through the pipeline and reports, per scenario
and in aggregate:

- presence accuracy (per-second, after calibration)
- detection latency when a person enters (seconds to first "occupied")
- false-positive rate while the room is truly empty
- breathing-rate error while still (bpm, mean absolute error)

All numbers are measured, never asserted. Today the source is the
simulator, so these are *simulator* results: they validate the pipeline
logic and catch regressions in CI. They say nothing about accuracy in a
real house until hardware captures replace the simulator — the harness
is source-agnostic precisely so that swap is a one-line change.

Usage:  python -m roomsense.evals [--seeds 0,1,2]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np

from .pipeline import PipelineConfig, PresencePipeline
from .scenarios import CALIBRATION_S, all_scenarios
from .simulator import CSISimulator, Scenario


@dataclass
class ScenarioResult:
    name: str
    accuracy: float
    false_positive_rate: float
    latencies_s: list[float] = field(default_factory=list)
    breathing_mae_bpm: float | None = None


def _entry_times(occupied: np.ndarray, fs: float) -> list[float]:
    entries = []
    prev = False
    for i, occ in enumerate(occupied):
        if occ and not prev:
            entries.append(i / fs)
        prev = bool(occ)
    return entries


def evaluate_scenario(scenario: Scenario, seed: int = 0) -> ScenarioResult:
    stream = CSISimulator(seed=seed).run(scenario)
    fs = stream.sample_rate_hz
    pipeline = PresencePipeline(PipelineConfig(sample_rate_hz=fs))

    predicted: dict[str, list[bool]] = {r: [] for r in stream.frames}
    breathing_est: dict[str, list[float | None]] = {r: [] for r in stream.frames}

    merged = [f for frames in stream.frames.values() for f in frames]
    merged.sort(key=lambda f: (f.timestamp, f.node_id))
    # Record state after every frame of that room, aligned to its labels.
    seen: dict[str, int] = {r: 0 for r in stream.frames}
    for frame in merged:
        state = pipeline.update(frame)
        predicted[frame.node_id].append(state.occupied)
        breathing_est[frame.node_id].append(state.breathing_bpm)
        seen[frame.node_id] += 1

    skip = int(CALIBRATION_S * fs)
    correct = total = fp = empty_total = 0
    latencies: list[float] = []
    breathing_errors: list[float] = []

    for room, truth in stream.occupied.items():
        pred = np.asarray(predicted[room], dtype=bool)
        truth = np.asarray(truth, dtype=bool)
        correct += int(np.sum(pred[skip:] == truth[skip:]))
        total += len(truth) - skip
        empty_mask = ~truth[skip:]
        fp += int(np.sum(pred[skip:][empty_mask]))
        empty_total += int(np.sum(empty_mask))

        for entry in _entry_times(truth, fs):
            idx = int(entry * fs)
            if idx > 0 and pred[idx - 1]:
                continue  # already (falsely) occupied; not a clean detection
            detected = np.argmax(pred[idx:]) if pred[idx:].any() else None
            if detected is not None:
                latencies.append(detected / fs)

        true_bpm = stream.breathing_bpm[room]
        for i, est in enumerate(breathing_est[room]):
            # Only score once the breathing window has had time to fill.
            if est is not None and true_bpm[i] > 0 and i > skip + int(35 * fs):
                breathing_errors.append(abs(est - true_bpm[i]))

    return ScenarioResult(
        name=scenario.name,
        accuracy=correct / total if total else 0.0,
        false_positive_rate=fp / empty_total if empty_total else 0.0,
        latencies_s=latencies,
        breathing_mae_bpm=float(np.mean(breathing_errors)) if breathing_errors else None,
    )


def run_evals(seeds: list[int] | None = None) -> list[ScenarioResult]:
    seeds = seeds or [0]
    results = []
    for scenario in all_scenarios():
        per_seed = [evaluate_scenario(scenario, seed=s) for s in seeds]
        results.append(
            ScenarioResult(
                name=scenario.name,
                accuracy=float(np.mean([r.accuracy for r in per_seed])),
                false_positive_rate=float(
                    np.mean([r.false_positive_rate for r in per_seed])
                ),
                latencies_s=[lat for r in per_seed for lat in r.latencies_s],
                breathing_mae_bpm=(
                    float(
                        np.mean(
                            [r.breathing_mae_bpm for r in per_seed
                             if r.breathing_mae_bpm is not None]
                        )
                    )
                    if any(r.breathing_mae_bpm is not None for r in per_seed)
                    else None
                ),
            )
        )
    return results


def format_scorecard(results: list[ScenarioResult]) -> str:
    lines = [
        "| Scenario | Presence accuracy | False-positive rate | "
        "Entry latency (mean) | Breathing MAE |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        latency = (
            f"{np.mean(r.latencies_s):.1f}s" if r.latencies_s else "—"
        )
        breathing = (
            f"{r.breathing_mae_bpm:.1f} bpm" if r.breathing_mae_bpm is not None else "—"
        )
        lines.append(
            f"| {r.name} | {r.accuracy:.1%} | {r.false_positive_rate:.1%} "
            f"| {latency} | {breathing} |"
        )
    overall = float(np.mean([r.accuracy for r in results]))
    lines.append(f"\nMean presence accuracy across scenarios: {overall:.1%}")
    lines.append("(Simulator results — see README honest-limitations.)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="roomsense eval harness")
    parser.add_argument("--seeds", default="0,1,2",
                        help="comma-separated simulator seeds")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(format_scorecard(run_evals(seeds)))


if __name__ == "__main__":
    main()
