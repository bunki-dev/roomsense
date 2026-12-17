"""Demo: simulator -> pipeline -> guardrailed agent tools.

Run from the repo root:  python examples/demo_agent.py
No hardware, no API key. Watch the tools answer as the simulated
person enters the lounge, sits down, and leaves — and note that the
bedroom (not opted in) is invisible to the agent.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roomsense.agent_tools import RoomSenseService
from roomsense.pipeline import PresencePipeline
from roomsense.scenarios import all_scenarios
from roomsense.sources import SimulatorSource


def main() -> None:
    scenario = next(s for s in all_scenarios() if s.name == "two_rooms_one_person")
    source = SimulatorSource(scenario, seed=0)
    service = RoomSenseService(
        pipeline=PresencePipeline(),
        opted_in_rooms={"lounge"},  # bedroom deliberately NOT opted in
    )

    checkpoints = {20: "person moving in lounge", 60: "person seated, breathing",
                   115: "person has left"}
    printed = set()
    for frame in source.frames():
        service.pipeline.update(frame)
        for at, label in checkpoints.items():
            if frame.timestamp >= at and at not in printed:
                printed.add(at)
                print(f"\n[t={at}s] {label}")
                print("  rooms_occupied():", service.rooms_occupied())
                print("  room_presence('lounge'):", service.room_presence("lounge"))
                print("  room_presence('bedroom'):", service.room_presence("bedroom"))
                print("  house_status():", service.house_status())

    print(f"\nAudit log: {len(service.audit_log)} tool calls recorded.")


if __name__ == "__main__":
    main()
