"""Labelled evaluation scenarios.

Every scenario starts with an empty room (the pipeline's calibration
window), then exercises one behaviour. These run against the simulator
today; the same harness will score recorded hardware captures later by
swapping the source.
"""

from __future__ import annotations

from .simulator import EMPTY, MOVING, STILL, RoomScenario, Scenario, Segment

CALIBRATION_S = 15.0


def _room(name: str, segments: list[Segment], interference: float = 0.0) -> RoomScenario:
    return RoomScenario(
        room=name,
        segments=[Segment(CALIBRATION_S, EMPTY), *segments],
        interference=interference,
    )


def all_scenarios() -> list[Scenario]:
    return [
        Scenario(
            name="empty_room",
            rooms=[_room("lounge", [Segment(105, EMPTY)])],
        ),
        Scenario(
            name="enter_move_leave",
            rooms=[
                _room(
                    "lounge",
                    [
                        Segment(30, MOVING),
                        Segment(20, EMPTY),
                        Segment(20, MOVING),
                        Segment(30, EMPTY),
                    ],
                )
            ],
        ),
        Scenario(
            name="sit_and_breathe_15bpm",
            rooms=[
                _room(
                    "lounge",
                    [
                        Segment(10, MOVING),
                        Segment(70, STILL, breathing_bpm=15),
                        Segment(10, MOVING),
                        Segment(30, EMPTY),
                    ],
                )
            ],
        ),
        Scenario(
            name="sit_and_breathe_12bpm",
            rooms=[
                _room(
                    "bedroom",
                    [
                        Segment(10, MOVING),
                        Segment(70, STILL, breathing_bpm=12),
                        Segment(30, EMPTY),
                    ],
                )
            ],
        ),
        Scenario(
            name="two_rooms_one_person",
            rooms=[
                _room(
                    "lounge",
                    [Segment(15, MOVING), Segment(60, STILL, breathing_bpm=16),
                     Segment(30, EMPTY)],
                ),
                _room("bedroom", [Segment(105, EMPTY)], interference=0.35),
            ],
        ),
        Scenario(
            name="neighbour_interference",
            rooms=[_room("bedroom", [Segment(105, EMPTY)], interference=0.6)],
        ),
        Scenario(
            name="brief_visit",
            rooms=[
                _room(
                    "kitchen",
                    [Segment(8, MOVING), Segment(40, EMPTY),
                     Segment(8, MOVING), Segment(40, EMPTY)],
                )
            ],
        ),
    ]
