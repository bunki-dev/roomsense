"""Agent tool layer with privacy guardrails.

An LLM agent (or any automation) should never see raw CSI. It gets
room-level answers only, only for rooms the household opted in, and
every call is audit-logged. This is the same pattern as a production
agent control plane: least-privilege tools, explicit consent scope,
and a record of who asked what.

Tools:
- ``rooms_occupied()``        -> list of opted-in rooms currently occupied
- ``room_presence(room)``     -> state for one opted-in room
- ``house_status()``          -> summary across opted-in rooms

Non-opted-in rooms are indistinguishable from non-existent rooms.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .pipeline import PresencePipeline


@dataclass
class AuditEntry:
    timestamp: float
    tool: str
    args: dict
    result_summary: str


@dataclass
class RoomSenseService:
    pipeline: PresencePipeline
    opted_in_rooms: set[str]
    audit_log: list[AuditEntry] = field(default_factory=list)

    # -- tools ---------------------------------------------------------

    def rooms_occupied(self) -> dict:
        occupied = [
            room
            for room in sorted(self.opted_in_rooms)
            if (state := self.pipeline.state(room)) and state.occupied
        ]
        result = {"occupied_rooms": occupied}
        self._audit("rooms_occupied", {}, str(occupied))
        return result

    def room_presence(self, room: str) -> dict:
        if room not in self.opted_in_rooms:
            # Same response whether the room exists or not: no oracle
            # for probing which rooms are sensed.
            result = {"room": room, "error": "room_not_available"}
            self._audit("room_presence", {"room": room}, "room_not_available")
            return result
        state = self.pipeline.state(room)
        if state is None:
            result = {"room": room, "error": "no_data_yet"}
        else:
            result = {
                "room": room,
                "occupied": state.occupied,
                "activity": state.activity,
                "breathing_bpm": (
                    round(state.breathing_bpm, 1) if state.breathing_bpm else None
                ),
            }
        self._audit("room_presence", {"room": room}, str(result.get("occupied")))
        return result

    def house_status(self) -> dict:
        rooms = {room: self.room_presence(room) for room in sorted(self.opted_in_rooms)}
        result = {
            "anyone_home": any(r.get("occupied") for r in rooms.values()),
            "rooms": rooms,
        }
        self._audit("house_status", {}, f"anyone_home={result['anyone_home']}")
        return result

    # -- internals -----------------------------------------------------

    def _audit(self, tool: str, args: dict, summary: str) -> None:
        self.audit_log.append(
            AuditEntry(timestamp=time.time(), tool=tool, args=args,
                       result_summary=summary)
        )


TOOL_SCHEMAS = [
    {
        "name": "rooms_occupied",
        "description": "List opted-in rooms that are currently occupied. "
                       "Room-level presence only; no raw sensor data.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "room_presence",
        "description": "Presence, activity (empty/moving/still) and breathing "
                       "rate estimate for one opted-in room.",
        "input_schema": {
            "type": "object",
            "properties": {"room": {"type": "string"}},
            "required": ["room"],
        },
    },
    {
        "name": "house_status",
        "description": "Whether anyone is home, plus per-room presence for "
                       "opted-in rooms.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
