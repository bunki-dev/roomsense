import socket
import threading

import numpy as np
import pytest

from roomsense.agent_tools import RoomSenseService
from roomsense.evals import evaluate_scenario
from roomsense.frames import CSIFrame, decode_frame, encode_frame
from roomsense.pipeline import PresencePipeline
from roomsense.scenarios import all_scenarios
from roomsense.simulator import CSISimulator, RoomScenario, Scenario, Segment
from roomsense.sources import ReplaySource, SimulatorSource, UDPSource, save_recording


def scenario_named(name):
    return next(s for s in all_scenarios() if s.name == name)


# -- simulator ---------------------------------------------------------

def test_simulator_is_deterministic():
    sc = scenario_named("enter_move_leave")
    a = CSISimulator(seed=7).run(sc)
    b = CSISimulator(seed=7).run(sc)
    for room in a.frames:
        for fa, fb in zip(a.frames[room], b.frames[room]):
            assert np.array_equal(fa.channel, fb.channel)


def test_simulator_labels_match_timeline():
    stream = CSISimulator(seed=0).run(scenario_named("sit_and_breathe_15bpm"))
    occupied = stream.occupied["lounge"]
    assert not occupied[:200].any()          # calibration window empty
    assert occupied[600:1200].all()          # seated period occupied
    assert stream.breathing_bpm["lounge"][1000] == 15


# -- frames ------------------------------------------------------------

def test_frame_round_trip():
    frame = CSIFrame("lounge", 12.5, np.array([1 + 2j, 0.5 - 0.25j, 3 + 0j]))
    decoded = decode_frame(encode_frame(frame))
    assert decoded.node_id == "lounge"
    assert decoded.timestamp == 12.5
    assert np.allclose(decoded.channel, frame.channel, atol=1e-6)


def test_frame_rejects_foreign_datagram():
    with pytest.raises(ValueError):
        decode_frame(b"hello world, not csi")


# -- pipeline ----------------------------------------------------------

def test_pipeline_detects_entry_and_exit():
    source = SimulatorSource(scenario_named("enter_move_leave"), seed=0)
    pipeline = PresencePipeline()
    states = {}
    for frame in source.frames():
        state = pipeline.update(frame)
        states[round(frame.timestamp)] = state.occupied
    assert states[10] is False   # calibration / empty
    assert states[30] is True    # moving in room
    assert states[110] is False  # left


def test_pipeline_still_person_stays_occupied():
    source = SimulatorSource(scenario_named("sit_and_breathe_15bpm"), seed=0)
    pipeline = PresencePipeline()
    final = None
    for frame in source.frames():
        if frame.timestamp > 80:
            break
        final = pipeline.update(frame)
    assert final.occupied
    assert final.activity == "still"
    assert final.breathing_bpm is not None
    assert abs(final.breathing_bpm - 15) <= 3


# -- evals -------------------------------------------------------------

def test_eval_empty_room_has_no_false_positives():
    result = evaluate_scenario(scenario_named("empty_room"), seed=0)
    assert result.accuracy == 1.0
    assert result.false_positive_rate == 0.0


def test_eval_presence_accuracy_is_high_on_simulator():
    for sc in all_scenarios():
        result = evaluate_scenario(sc, seed=1)
        assert result.accuracy > 0.85, (sc.name, result.accuracy)


# -- sources -----------------------------------------------------------

def test_recording_round_trip(tmp_path):
    stream = CSISimulator(seed=3).run(scenario_named("brief_visit"))
    path = tmp_path / "rec.npz"
    save_recording(path, stream)
    frames = list(ReplaySource(path).frames())
    assert len(frames) == len(stream.frames["kitchen"])
    assert np.allclose(frames[0].channel, stream.frames["kitchen"][0].channel)


def test_udp_source_ingests_frames():
    port = 55123
    source = UDPSource(host="127.0.0.1", port=port, timeout_s=3.0)
    received = []

    def collect():
        received.extend(source.frames(max_frames=2))

    thread = threading.Thread(target=collect)
    thread.start()
    import time
    time.sleep(0.3)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for i in range(2):
            frame = CSIFrame("lounge", float(i), np.ones(56, dtype=complex))
            sock.sendto(encode_frame(frame), ("127.0.0.1", port))
    except PermissionError:
        pytest.skip("UDP sockets not permitted in this environment")
    thread.join(timeout=5)
    assert [f.timestamp for f in received] == [0.0, 1.0]


# -- agent guardrails --------------------------------------------------

def _service_with_person_in_lounge():
    source = SimulatorSource(scenario_named("two_rooms_one_person"), seed=0)
    pipeline = PresencePipeline()
    for frame in source.frames():
        if frame.timestamp > 60:
            break
        pipeline.update(frame)
    return RoomSenseService(pipeline=pipeline, opted_in_rooms={"lounge"})


def test_agent_tools_answer_for_opted_in_room():
    service = _service_with_person_in_lounge()
    assert service.rooms_occupied() == {"occupied_rooms": ["lounge"]}
    presence = service.room_presence("lounge")
    assert presence["occupied"] is True
    assert service.house_status()["anyone_home"] is True


def test_agent_tools_hide_non_opted_in_room():
    service = _service_with_person_in_lounge()
    # Bedroom exists and is sensed, but not opted in: invisible.
    assert service.room_presence("bedroom")["error"] == "room_not_available"
    # Indistinguishable from a room that does not exist at all.
    assert service.room_presence("garage")["error"] == "room_not_available"
    assert "bedroom" not in service.house_status()["rooms"]


def test_agent_tools_audit_every_call():
    service = _service_with_person_in_lounge()
    service.rooms_occupied()
    service.room_presence("bedroom")
    tools = [entry.tool for entry in service.audit_log]
    assert tools == ["rooms_occupied", "room_presence"]
