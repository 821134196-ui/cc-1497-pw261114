"""Soak / benchmark entry point.

Runs a matrix of scenarios and policies, optionally under injected crashes,
lost result carriers and a slow long-tail partition, verifies every run against
the single-process oracle, and reports the scheduling and cost signals:

``strict_rounds`` vs ``lead_rounds``, ``max_lead`` (how far a partition ran
ahead of the barrier), ``attempts``, ``duplicates_suppressed``,
``pairs_discovered`` (distinct relations) and ``duplicate_ratio`` (how much
re-expansion the engine absorbed without storing a pair twice).

Exit status is non-zero unless every case matches the oracle and the on-disk
contract holds.  ``--json`` emits one record per line for piping into a
notebook.
"""

from __future__ import annotations

import argparse
import json
import sys

from .coordinator import Chaos
from .graph import build_scenario
from .harness import run_case

MATRIX = {
    "chain": dict(n=40),
    "cycles": dict(n_parts=6, cycle_size=5),
    "layered": dict(width=8, layers=6),
    "mixed": dict(seed=7, clusters=4, cluster_size=12, bridges=30),
    "cross_hotspot": dict(hot_fan_in=80, spokes=8, depth=4),
}


def _case(scenario: str, parts: int, policy: str, fault: bool, tmpdir: str) -> dict:
    graph = build_scenario(scenario, parts, **MATRIX[scenario])
    chaos = None
    if fault:
        chaos = Chaos(
            crashes=[(1, 2), (2, parts - 1)],
            lost_mailboxes=[(0, 1), (2, 3)],
            slow={parts - 1: 0.05},
        )
    verdict, report, store = run_case(
        graph,
        policy=policy,
        chaos=chaos,
        db_path=f"{tmpdir}/{scenario}-{parts}-{policy}-{int(fault)}.db",
        verify_reference=True,
    )
    try:
        counters = store.counters()
        discovered = counters.get("pairs_discovered", 0)
        dups = counters.get("duplicates_suppressed", 0)
        record = {
            "scenario": scenario,
            "partitions": parts,
            "policy": policy,
            "faults": fault,
            "ok": verdict.ok,
            "closure_size": verdict.closure_size,
            "expected_size": verdict.expected_size,
            "rounds": verdict.rounds,
            "attempts": verdict.attempts,
            "max_lead": verdict.max_lead,
            "pairs_discovered": discovered,
            "base_edges": counters.get("base_edges", 0),
            "duplicates_suppressed": dups,
            "duplicate_ratio": round(dups / max(1, discovered), 3),
            "deliveries_cross": counters.get("deliveries_cross", 0),
            "deliveries_local": counters.get("deliveries_local", 0),
            "attempts_lost": counters.get("attempts_lost", 0),
            "accession_shape": counters.get("pairs_discovered", 0) + counters.get("base_edges", 0) == verdict.closure_size,
            "invariants": verdict.invariants,
        }
    finally:
        store.close()
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="closure-harness")
    parser.add_argument("--scenarios", nargs="*", default=list(MATRIX))
    parser.add_argument("--partitions", nargs="*", type=int, default=[4, 8])
    parser.add_argument("--policies", nargs="*", default=["strict", "lead"])
    parser.add_argument("--faults", action="store_true", help="also run the fault-injection variant")
    parser.add_argument("--json", action="store_true", help="one JSON object per line")
    parser.add_argument("--dir", default=None, help="directory for state databases")
    args = parser.parse_args(argv)

    import tempfile

    tmpdir = args.dir or tempfile.mkdtemp()
    failures = 0
    for scenario in args.scenarios:
        for parts in args.partitions:
            for policy in args.policies:
                for fault in ([False, True] if args.faults else [False]):
                    record = _case(scenario, parts, policy, fault, tmpdir)
                    if args.json:
                        print(json.dumps(record, sort_keys=True))
                    else:
                        print(
                            f"{record['scenario']:14s} p={record['partitions']:2d} {record['policy']:6s}"
                            f" fault={int(record['faults'])} {'OK' if record['ok'] else 'FAIL':4s}"
                            f" size={record['closure_size']:5d}/{record['expected_size']:5d}"
                            f" rounds={record['rounds']:3d} att={record['attempts']:4d}"
                            f" lead={record['max_lead']:2d} dup={record['duplicates_suppressed']:5d}"
                            f" ratio={record['duplicate_ratio']:.2f}"
                            f" lost={record['attempts_lost']}"
                        )
                    if not record["ok"] or not record["accession_shape"]:
                        failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
