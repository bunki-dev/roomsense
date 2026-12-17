"""Command line: simulate, record, evaluate.

    python -m roomsense.cli eval
    python -m roomsense.cli record two_rooms_one_person --out demo.npz
    python -m roomsense.cli listen --port 5005   # live ESP32 nodes (future)
"""

from __future__ import annotations

import argparse

from .evals import format_scorecard, run_evals
from .pipeline import PresencePipeline
from .scenarios import all_scenarios
from .simulator import CSISimulator
from .sources import UDPSource, save_recording


def main() -> None:
    parser = argparse.ArgumentParser(prog="roomsense")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="run the eval harness")
    p_eval.add_argument("--seeds", default="0,1,2")

    p_rec = sub.add_parser("record", help="record a scenario to .npz")
    p_rec.add_argument("scenario")
    p_rec.add_argument("--seed", type=int, default=0)
    p_rec.add_argument("--out", required=True)

    p_listen = sub.add_parser("listen", help="ingest live UDP frames from ESP32 nodes")
    p_listen.add_argument("--port", type=int, default=5005)
    p_listen.add_argument("--rooms", default="lounge,bedroom")

    args = parser.parse_args()

    if args.command == "eval":
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        print(format_scorecard(run_evals(seeds)))
    elif args.command == "record":
        scenario = next(s for s in all_scenarios() if s.name == args.scenario)
        stream = CSISimulator(seed=args.seed).run(scenario)
        save_recording(args.out, stream)
        print(f"Recorded {args.scenario} -> {args.out}")
    elif args.command == "listen":
        pipeline = PresencePipeline()
        print(f"Listening for CSI frames on UDP :{args.port} (Ctrl-C to stop)")
        for frame in UDPSource(port=args.port).frames():
            state = pipeline.update(frame)
            if frame.timestamp % 1.0 < 0.05:
                print(
                    f"{state.room}: occupied={state.occupied} "
                    f"activity={state.activity} breathing={state.breathing_bpm}"
                )


if __name__ == "__main__":
    main()
