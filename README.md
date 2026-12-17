# roomsense

**WiFi CSI room-presence sensing — simulator-first, evals-driven, privacy-guarded.**

ESP32-S3 nodes can read WiFi Channel State Information (CSI): how the radio
channel between a router and a receiver is perturbed by people in the room.
That makes camera-free presence detection possible — including the case PIR
sensors get wrong, a person sitting perfectly still.

This repo builds the whole software stack **before the hardware arrives**:
a physics-plausible CSI simulator, a presence pipeline, a labelled eval
harness, guardrailed agent tools (MCP), and a static web demo. When the
boards land, only the frame source changes.

Inspired by [RuView](https://github.com/ruvnet/RuView) (MIT). This is original
code, not a fork; RuView's ESP32 CSI firmware is the planned hardware feeder.

## Demo

Open [`web/index.html`](web/index.html) — self-contained replays of five
simulated scenarios (enter/sit/leave, two rooms two people, brief visit,
empty house with neighbour interference, sit-and-breathe), picked from
chips above the floor plan. Every series is computed by running the real
pipeline over the simulator in `scripts/make_demo_data.py` — nothing is
hand-faked — and the page embeds a fresh eval scorecard from the same run.
Extras: a "Signal heat" toggle (glow = CSI motion/deviation energy around
each node, a visualisation rather than a measured field map), person-event
ticks on the scrub bar, 1x/2x/4x speed, and space/arrow keyboard controls.
No backend, no key. Regenerate its data with
`python scripts/make_demo_data.py`.

### Your own floor plan

Two ways to put your house in the demo, both fully client-side (nothing is
uploaded anywhere; the layout lives in your browser's local storage and can
be exported/imported as JSON):

- **Use my floor plan** — load an image of your house plan (e.g. one saved
  from your property listing on realestate.com.au), then tap each room's
  corners to trace it, name it, assign it a sensed series (or leave it
  unsensed), and tap where the ESP32 node and the seat/bed spot are.
- **Build my layout** — no image handy? Draw rooms as rectangles on a blank
  canvas: drag to move, drag a corner to resize, name each room, assign a
  series, place node + seat points.

Either way the figure stays inside the room you drew. CSI gives presence,
activity and breathing per room — not coordinates — so the figure's exact
position remains illustrative, driven by the detected activity.

### Objects

An object palette ("Add objects" on the demo plan, or inside the room
editor on your own plan) places furniture and other objects — sofa,
armchair, bed, TV, table, plant, pet bed, fridge, desk, door. Tap a
palette item, tap the plan to place it, drag to move, rotate in 90°
steps, delete. Objects are stored in normalised coordinates, so they save
with the layout (local storage + JSON export/import) and stay put on a
letterboxed floor-plan image.

The demo scene also includes a cat, a robot vacuum, a ceiling fan and
animated doors, with a detection log under the plan. **Those are scripted
simulation only**, shown to explore the UI: real CSI today gives presence,
activity and breathing per room, and classifying pets or objects from CSI
is a roadmap research item. Person events in the log are derived from the
pipeline series transitions for whichever scenario is replaying;
pet/vacuum/fan entries are tagged SIMULATED.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                              # 13 tests
python -m roomsense.evals              # eval scorecard (simulator)
python examples/demo_agent.py          # agent tools over a simulated house
python -m roomsense.cli record two_rooms_one_person --out demo.npz
```

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        SIM[CSI simulator<br/>seeded, labelled]
        REP[Replay<br/>.npz recordings]
        UDP[UDP listener<br/>ESP32-S3 nodes]
    end
    SIM --> PIPE
    REP --> PIPE
    UDP --> PIPE
    PIPE[Presence pipeline<br/>calibration · motion score<br/>baseline deviation · breathing FFT<br/>hysteresis state machine]
    PIPE --> EVAL[Eval harness<br/>labelled scenarios<br/>accuracy · FP rate · latency]
    PIPE --> TOOLS[Agent tools<br/>rooms_occupied · room_presence<br/>house_status]
    TOOLS --> GUARD[Privacy guardrails<br/>opt-in rooms · room-level only<br/>audit log]
    GUARD --> MCP[MCP server]
```

One frame interface (`roomsense.frames.CSIFrame`) for every source, so the
pipeline, evals and tools are identical whether frames come from the
simulator, a recording, or live hardware. The UDP wire format is documented
in [`roomsense/frames.py`](roomsense/frames.py) and unit-tested.

## How presence is detected

- **Moving** — per-subcarrier amplitude swings far above the empty-room
  noise floor.
- **Still** — the hard case. A seated person shifts the mean amplitude
  vector away from the calibrated empty-room baseline, and breathing adds
  a small periodic modulation. Detection = sustained baseline deviation;
  breathing rate = FFT peak in the 0.1–0.5 Hz band over a 30 s window.
- **State machine** — hysteresis thresholds plus a short hold time turn
  noisy per-window scores into stable occupied/empty transitions.

## Eval scorecard

Measured with `python -m roomsense.evals --seeds 0,1,2` (deterministic;
CI runs the same command):

| Scenario | Presence accuracy | False-positive rate | Entry latency (mean) | Breathing MAE |
|---|---|---|---|---|
| empty_room | 100.0% | 0.0% | — | — |
| enter_move_leave | 94.1% | 11.8% | 0.0s | — |
| sit_and_breathe_15bpm | 97.5% | 9.8% | 0.0s | 1.1 bpm |
| sit_and_breathe_12bpm | 97.3% | 9.8% | 0.0s | 0.1 bpm |
| two_rooms_one_person | 98.6% | 2.2% | 0.0s | 0.9 bpm |
| neighbour_interference | 100.0% | 0.0% | — | — |
| brief_visit | 93.9% | 7.4% | 0.0s | — |

Mean presence accuracy across scenarios: **97.3%** (simulator).
Most residual error is exit lag: the state machine deliberately holds
"occupied" briefly after scores drop, trading false positives at
transitions for stability.

## Agent tools & privacy

An LLM agent never sees raw CSI. It gets three room-level tools —
`rooms_occupied`, `room_presence(room)`, `house_status` — behind
guardrails (`roomsense/agent_tools.py`):

- **Opt-in rooms only.** A non-opted-in room returns the same response as
  a room that doesn't exist, so tools can't be used to probe which rooms
  are sensed. Housemates' rooms stay off unless they agree.
- **Room-level answers only.** No raw frames, no traces, no identity —
  CSI presence can't tell *who* someone is, and the tools don't pretend to.
- **Audit log.** Every tool call is recorded with its arguments.

Run the MCP server (simulator feed by default, `--source udp` for hardware):

```bash
pip install -e ".[mcp]"
python -m roomsense.mcp_server --rooms lounge,bedroom
```

## Honest limitations

- **All results above are simulator results.** The simulator reproduces
  statistical effects of multipath CSI (motion swings, static body offset,
  breathing modulation, neighbour leakage); it is not validated against
  any real room. Real-house accuracy is unknown until hardware captures
  replace the simulator in the same eval harness — that swap is the point
  of the source-agnostic design.
- **Entry latency reads 0.0s** because the simulator perturbs the channel
  instantly. Meaningful latency numbers need hardware.
- **No pose estimation, no person counting, no identification.** A few
  CSI nodes cannot credibly do those; projects claiming skeleton tracking
  from commodity WiFi are, at best, unvalidated. This repo claims
  room-level presence, activity (moving/still) and a breathing estimate.
- **Calibration assumes an initially empty room** for ~10 s. Baseline
  drift over days (furniture moved, doors) needs adaptive recalibration —
  planned, not built.
- Breathing estimates need a still occupant and ~30 s of data; motion
  invalidates them and the pipeline says so (`breathing_bpm: null`).

## Hardware roadmap

1. 4× ESP32-S3 Mini nodes (~A$9 each) — one per room, USB-C powered.
2. Flash RuView-style CSI firmware; nodes stream frames over UDP in the
   documented `RSN1` format to `roomsense.sources.UDPSource`
   (`python -m roomsense.cli listen`).
3. Capture labelled real-room recordings (`.npz` via `save_recording`),
   re-run the identical eval harness, publish the real numbers next to
   the simulator ones — including where they get worse.
4. Adaptive baseline recalibration; per-room threshold tuning from data.
5. Guided per-room calibration scan once hardware is in: capture an empty
   baseline, then a labelled walk-through, per room — the "scan my house"
   flow, done with CSI data rather than a camera.
6. Future: native-app LiDAR room scanning (e.g. iPhone RoomPlan) to generate
   the floor plan automatically — needs a native app, so it is roadmap only;
   the web demo's upload/builder covers layout setup today.

## Related work

Part of a series of agent/evals projects:
[trolley](https://github.com/bunki-dev/trolley) (supermarket agent with
deterministic evals), [fitbasket](https://github.com/bunki-dev/fitbasket),
[shelftalk](https://github.com/bunki-dev/shelftalk) (text-to-SQL with
guardrails). Same pattern throughout: measure honestly, guard the tools,
show the misses.

## Licence

MIT — see [LICENSE](LICENSE).
