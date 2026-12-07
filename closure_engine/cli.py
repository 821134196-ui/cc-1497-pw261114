"""Run a scenario end to end and print a machine-readable report.

Examples::

    python -m closure_engine.cli run --scenario mixed --partitions 8 --policy lead
    python -m closure_engine.cli run --scenario cross_hotspot --partitions 8 \\
        --slow 3:0.4 --crashes 2:1 --lost-mailbox 1:4
    python -m closure_engine.cli run --graph graph.json --db state.db
    python -m closure_engine.cli run --scenario mixed --db state.db   # same db resumes
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from .coordinator import Chaos, Coordinator
from .graph import Graph, build_scenario
from .reference import reference_closure
from .store import Store


def _parse_fault(text: str) -> tuple[int, int]:
    round_s, part_s = text.split(":")
    return int(round_s), int(part_s)


def _parse_slow(text: str) -> dict[int, float]:
    part_s, seconds_s = text.split(":")
    return {int(part_s): float(seconds_s)}


def run_command(args: argparse.Namespace) -> int:
    db_path = args.db or (str(Path(tempfile.mkdtemp()) / "closure.db"))
    if args.graph:
        graph = Graph.load(args.graph)
    else:
        graph = build_scenario(args.scenario, args.partitions, **json.loads(args.params))

    crashes = [_parse_fault(t) for t in args.crashes]
    lost = [_parse_fault(t) for t in args.lost_mailbox]
    slow: dict[int, float] = {}
    for spec in args.slow:
        slow.update(_parse_slow(spec))
    chaos = Chaos(crashes=crashes, lost_mailboxes=lost, slow=slow,
                  kill_coordinator_after=args.kill_after)

    store = Store(db_path)
    seeded = store.closure_size() > 0
    coordinator = Coordinator(graph, store, chaos=chaos)
    report = coordinator.run(policy=args.policy, max_rounds=args.max_rounds)
    expected = reference_closure(graph) if args.verify else None
    actual = store.closure()
    payload = {
        "mode": "resume" if seeded else "fresh",
        "policy": args.policy,
        "db": db_path,
        "scenario": graph.name,
        "graph": graph.stats(),
        "report": report.to_dict(),
        "diagnostics": store.diagnostics(),
        "integrity": store.integrity_check(),
    }
    if expected is not None:
        payload["expected_size"] = len(expected)
        payload["matches_reference"] = actual == expected
    store.close()
    print(json.dumps(payload, indent=2, sort_keys=True))
    if expected is not None and (actual != expected or report.status != "complete"):
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="closure-engine")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="execute a scenario to its fixed point")
    run.add_argument("--scenario", default="mixed")
    run.add_argument("--partitions", type=int, default=8)
    run.add_argument("--params", default="{}", help="JSON kwargs for the scenario builder")
    run.add_argument("--graph", default=None, help="load a saved graph instead of a scenario")
    run.add_argument("--db", default=None, help="state database (fresh temp file if omitted)")
    run.add_argument("--policy", default="strict", choices=["strict", "lead"])
    run.add_argument("--crashes", action="append", default=[], metavar="ROUND:PART")
    run.add_argument("--lost-mailbox", action="append", default=[], metavar="ROUND:PART")
    run.add_argument("--slow", action="append", default=[], metavar="PART:SECONDS")
    run.add_argument("--kill-after", type=int, default=None, help="simulate coordinator death after N attempts")
    run.add_argument("--max-rounds", type=int, default=10_000)
    run.add_argument("--verify", action="store_true", help="compare against the reference closure")
    run.set_defaults(func=run_command)

    generate = sub.add_parser("generate", help="write a scenario graph to JSON")
    generate.add_argument("--scenario", default="mixed")
    generate.add_argument("--partitions", type=int, default=8)
    generate.add_argument("--params", default="{}")
    generate.add_argument("--out", required=True)
    generate.set_defaults(func=lambda a: (Graph.save(build_scenario(a.scenario, a.partitions, **json.loads(a.params)), a.out) or 0))

    args = parser.parse_args(argv)
    code = args.func(args)
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
