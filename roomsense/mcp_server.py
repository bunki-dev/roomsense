"""MCP server exposing the guardrailed roomsense tools.

Runs the simulator scenario by default so it works with no hardware;
point it at UDP when ESP32 nodes exist:

    python -m roomsense.mcp_server                 # simulator feed
    python -m roomsense.mcp_server --source udp    # live nodes on :5005

Requires the optional ``mcp`` package (pip install "roomsense[mcp]").
Without it, the tool definitions in ``roomsense.agent_tools`` can be
registered with any agent framework directly.
"""

from __future__ import annotations

import argparse
import threading

from .agent_tools import RoomSenseService
from .pipeline import PresencePipeline
from .scenarios import all_scenarios
from .sources import SimulatorSource, UDPSource


def _feed(service: RoomSenseService, source) -> None:
    for frame in source.frames():
        service.pipeline.update(frame)


def build_service(source_kind: str, rooms: set[str]) -> RoomSenseService:
    pipeline = PresencePipeline()
    service = RoomSenseService(pipeline=pipeline, opted_in_rooms=rooms)
    if source_kind == "udp":
        source = UDPSource()
    else:
        scenario = next(s for s in all_scenarios() if s.name == "two_rooms_one_person")
        source = SimulatorSource(scenario, seed=0)
    thread = threading.Thread(target=_feed, args=(service, source), daemon=True)
    thread.start()
    return service


def main() -> None:
    parser = argparse.ArgumentParser(description="roomsense MCP server")
    parser.add_argument("--source", choices=["simulator", "udp"], default="simulator")
    parser.add_argument("--rooms", default="lounge,bedroom",
                        help="comma-separated opted-in rooms")
    args = parser.parse_args()

    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit(
            'The MCP server needs the optional dependency: pip install "roomsense[mcp]"'
        )

    service = build_service(args.source, set(args.rooms.split(",")))
    mcp = FastMCP("roomsense")

    @mcp.tool()
    def rooms_occupied() -> dict:
        """List opted-in rooms that are currently occupied."""
        return service.rooms_occupied()

    @mcp.tool()
    def room_presence(room: str) -> dict:
        """Presence, activity and breathing estimate for one opted-in room."""
        return service.room_presence(room)

    @mcp.tool()
    def house_status() -> dict:
        """Whether anyone is home, plus per-room presence (opted-in rooms)."""
        return service.house_status()

    mcp.run()


if __name__ == "__main__":
    main()
