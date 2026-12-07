"""Multi-workload test input and correctness harness.

The harness runs the distributed engine and compares it with a single-process
oracle, then checks the on-disk contract.  It is used by the test-suite for the
small scenarios and by ``closure_engine.soak`` for the matrix runs.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .coordinator import Chaos, Coordinator, RunReport
from .graph import Graph
from .reference import reference_closure, worklist_closure
from .store import Store


@dataclass
class Verdict:
    scenario: str
    policy: str
    status: str
    matches_reference: bool
    closure_size: int
    expected_size: int
    digest: str
    expected_digest: str
    invariants: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    rounds: int = 0
    max_lead: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.matches_reference and self.status == "complete" and not self.invariants

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "policy": self.policy,
            "status": self.status,
            "ok": self.ok,
            "matches_reference": self.matches_reference,
            "closure_size": self.closure_size,
            "expected_size": self.expected_size,
            "digest": self.digest,
            "expected_digest": self.expected_digest,
            "invariants": self.invariants,
            "diagnostics": self.diagnostics,
            "attempts": self.attempts,
            "rounds": self.rounds,
            "max_lead": self.max_lead,
            "notes": self.notes,
        }


def _expected_digest(pairs: set[tuple[str, str]]) -> str:
    import hashlib

    h = hashlib.sha256()
    for x, y in sorted(pairs):
        h.update(f"{x}\x00{y}\x01".encode())
    return h.hexdigest()


def run_case(
    graph: Graph,
    *,
    policy: str = "strict",
    chaos: Chaos | None = None,
    db_path: str | None = None,
    verify_reference: bool = False,
    executor_factory=None,
) -> tuple[Verdict, RunReport, Store]:
    path = db_path or str(Path(tempfile.mkdtemp()) / "closure.db")
    store = Store(path)
    coordinator = Coordinator(graph, store, chaos=chaos, executor_factory=executor_factory)
    report = coordinator.run(policy=policy)
    expected = reference_closure(graph) if verify_reference else worklist_closure(graph)
    verdict = Verdict(
        scenario=graph.name,
        policy=policy,
        status=report.status,
        matches_reference=store.closure() == expected,
        closure_size=store.closure_size(),
        expected_size=len(expected),
        digest=report.digest,
        expected_digest=_expected_digest(expected),
        invariants=store.invariants(),
        diagnostics=store.diagnostics(),
        attempts=report.attempts,
        rounds=len(report.rounds),
        max_lead=max((max(r.lead_max.values()) if r.lead_max else 0) for r in report.rounds),
    )
    if not verdict.matches_reference:
        missing = expected - store.closure()
        extra = store.closure() - expected
        verdict.notes.append(f"missing={len(missing)} extra={len(extra)}")
    return verdict, report, store
