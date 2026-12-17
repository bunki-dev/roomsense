"""roomsense — WiFi CSI room-presence sensing, simulator-first."""

from .agent_tools import RoomSenseService
from .frames import CSIFrame
from .pipeline import PresencePipeline, RoomState
from .simulator import CSISimulator, Scenario

__all__ = [
    "CSIFrame",
    "CSISimulator",
    "PresencePipeline",
    "RoomSenseService",
    "RoomState",
    "Scenario",
]
__version__ = "0.1.0"
