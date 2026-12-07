"""Round coordinator for the partitioned closure.

The coordinator is stateless with respect to correctness.  Its in-memory
``local_round`` counters are a scheduling convenience; the work front is
rebuilt from two durable facts on every pass:

* ``pairs.expanded`` -- which derived pairs still owe a propagation;
* ``mailbox``        -- which pointwise deliveries have been accepted but not
  yet absorbed by the owning partition.

That split is the answer to the recovery requirement.  Recording only "round
*R* completed" is not enough: a pair accepted in round *R* whose propagation
never committed is invisible to a round counter but visible as ``expanded=0``;
a delivery written by the producer but never read by the destination is
invisible to a round counter but visible as a mailbox row.  Both are picked up
on restart.  An attempt is committed atomically with its pair insertions,
expanded markers and mailbox rows, so an interrupted attempt leaves either its
complete result or nothing at all.

Two execution policies share the same durable protocol:

``strict``
    Every partition runs the same global round and the coordinator waits for
    *all* of them before advancing.  A long-tail partition (one holding a hot
    destination) stalls every other partition, even ones with only local work.

``lead``
    A partition that has drained its inbox and holds only pairs it owns may
    start its next local round without waiting for the barrier.  Correctness
    does not depend on round order: expansion of ``(x, y)`` joins the static
    base edges leaving ``y``, so a pair is complete the first time it is
    expanded and re-expansion is suppressed.  Ownership makes cross-partition
    results immutable until the destination absorbs them, so running ahead
    cannot duplicate or lose a relation -- it only changes which round a pair
    is discovered in.  The coordinator still refuses to declare success until
    the *global* front is empty.
"""

from __future__ import annotations

import concurrent.futures as cf
import time
from dataclasses import dataclass, field, replace
from typing import Callable

from .graph import Graph
from .store import Store
from .worker import AttemptResult, PartitionWorker


class Chaos:
    """One-shot fault injection, keyed by (kind, round, part).

    Each fault fires the first time its key is attempted; retries at the same
    round then succeed, which is what a transient crash looks like.  ``slow``
    adds a per-partition delay to model a long-tail partition.
    """

    def __init__(self, *, crashes=(), lost_mailboxes=(), slow=None, slow_rounds=None, kill_coordinator_after=None):
        self._crashes = set(crashes)
        self._lost = set(lost_mailboxes)
        self.slow: dict[int, float] = dict(slow or {})
        self.slow_rounds: dict[tuple[int, int], float] = dict(slow_rounds or {})
        self.kill_coordinator_after = kill_coordinator_after

    def consume_crash(self, round_no: int, part: int) -> bool:
        key = (round_no, part)
        if key in self._crashes:
            self._crashes.discard(key)
            return True
        return False

    def consume_lost_mailbox(self, round_no: int, part: int) -> bool:
        key = (round_no, part)
        if key in self._lost:
            self._lost.discard(key)
            return True
        return False

    def delay(self, part: int, round_no: int) -> float:
        return max(self.slow.get(part, 0.0), self.slow_rounds.get((round_no, part), 0.0))


@dataclass
class RoundReport:
    round_no: int
    results: list[AttemptResult]
    wall_seconds: float
    stragglers: list[int] = field(default_factory=list)
    lead_max: dict[int, int] = field(default_factory=dict)
    dispatched: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "round": self.round_no,
            "wall_seconds": round(self.wall_seconds, 4),
            "dispatched": self.dispatched,
            "stragglers": self.stragglers,
            "lead_max": self.lead_max,
            "attempts": [
                {
                    "part": r.part,
                    "status": r.status,
                    "expanded": r.expanded,
                    "new_local": r.new_local,
                    "new_cross": r.new_cross,
                    "duplicates": r.duplicates,
                    "local_fastpath": r.local_fastpath,
                    "seconds": round(r.seconds, 4),
                    "note": r.note,
                }
                for r in self.results
            ],
        }


@dataclass
class RunReport:
    rounds: list[RoundReport]
    status: str                       # complete | interrupted
    closure_size: int
    digest: str
    counters: dict[str, int]
    attempts: int
    wall_seconds: float
    invariants: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "rounds": [r.to_dict() for r in self.rounds],
            "closure_size": self.closure_size,
            "digest": self.digest,
            "counters": self.counters,
            "attempts": self.attempts,
            "wall_seconds": round(self.wall_seconds, 4),
            "invariants": self.invariants,
        }


class _InlineExecutor:
    """Deterministic executor: run each task inline, in submission order."""

    class _Ready(cf.Future):  # type: ignore[misc]
        def __init__(self, value) -> None:
            super().__init__()
            self.set_result(value)

    def submit(self, fn, *args, **kwargs):
        return self._Ready(fn(*args, **kwargs))

    def shutdown(self, wait: bool = True) -> None:
        pass


class _CoordinatorKilled(BaseException):
    """Simulated coordinator death between dispatches."""


def _run_worker_attempt(
    graph_dict: dict,
    db_path: str,
    part: int,
    round_no: int,
    crash_before_commit: bool,
    lose_own_mailbox: bool,
    delay: float,
) -> AttemptResult:
    """Module-level entry point so a process pool can run one attempt.

    Each attempt gets its own connection and worker: threads and processes
    never share a sqlite handle, and WAL lets the coordinator keep reading the
    ledger while attempts commit.
    """
    if delay:
        time.sleep(delay)
    graph = Graph.from_dict(graph_dict)
    with Store(db_path) as worker_store:
        worker = PartitionWorker(graph, part, worker_store)
        result = worker.run_attempt(
            round_no,
            crash_before_commit=crash_before_commit,
            lose_own_mailbox=lose_own_mailbox,
        )
    # Report the wall time the *coordinator* observed for this attempt, i.e.
    # including any injected delay, so straggler accounting is honest.
    return replace(result, seconds=result.seconds + delay)


class Coordinator:
    def __init__(
        self,
        graph: Graph,
        store: Store,
        *,
        chaos: Chaos | None = None,
        executor_factory: Callable[[], object] | None = None,
    ) -> None:
        self.graph = graph
        self.store = store
        self.chaos = chaos or Chaos()
        self.n_parts = graph.partitioner.n_partitions
        self.local_round: dict[int, int] = {p: -1 for p in graph.partitions()}
        self.results_by_round: list[RoundReport] = []
        self.attempts = 0
        self._executor_factory = executor_factory
        self._graph_dict = graph.to_dict()
        self.lead_retries: dict[int, int] = {}
        self._ensure_seeded()

    # -- seeding -----------------------------------------------------------

    def _ensure_seeded(self) -> None:
        if self.store.closure_size() == 0 and self.graph.edges:
            inserted = self.store.seed_edges(self.graph.edges, self.graph.partitioner.owner)
            self.store.bump("base_edges", inserted)

    # -- public entry point ------------------------------------------------

    def run(self, *, policy: str = "strict", max_rounds: int = 10_000) -> RunReport:
        started = time.perf_counter()
        executor = self._executor_factory() if self._executor_factory else _InlineExecutor()
        interrupted = False
        try:
            self._recover_open_attempts()
            round_no = self._resume_round()
            while not self._settled():
                if round_no > max_rounds:
                    raise RuntimeError(f"round limit {max_rounds} exceeded")
                report = self._run_round(round_no, policy=policy, executor=executor)
                self.results_by_round.append(report)
                if report.dispatched == 0:
                    # Under the lead policy a partition can tag deliveries for
                    # a local round far ahead of the global barrier; those are
                    # durable but not due yet.  Skip the idle global rounds
                    # instead of walking them one at a time.
                    due = self._next_due_round(round_no)
                    if due is None:
                        break
                    round_no = max(round_no + 1, due)
                else:
                    round_no += 1
        except _CoordinatorKilled:
            interrupted = True
        finally:
            try:
                executor.shutdown(wait=True)
            except Exception:
                pass
        return RunReport(
            rounds=self.results_by_round,
            status="interrupted" if interrupted else "complete",
            closure_size=self.store.closure_size(),
            digest=self.store.digest(),
            counters=self.store.counters(),
            attempts=self.attempts,
            wall_seconds=time.perf_counter() - started,
            invariants=self.store.invariants(),
        )

    # -- settlement --------------------------------------------------------

    def _settled(self) -> bool:
        return (not self.store.unexpanded_pairs()) and self.store.mailbox_count() == 0

    def _recover_open_attempts(self) -> None:
        """A crashed attempt left an ``open`` marker but no committed output."""
        for round_no, part in self.store.open_attempts():
            self.store.mark_lost(round_no, part, note="recovered on restart")

    def _resume_round(self) -> int:
        """First global round with outstanding work, reconstructing from the ledger.

        A restarted coordinator holds no round counter.  The earliest undelivered
        mailbox row and the earliest unexpanded pair are the only facts needed;
        neither exists when the previous run died before its first discovery.
        """
        candidates = []
        mb = self.store.min_mailbox_round()
        if mb is not None:
            candidates.append(mb)
        un = self.store.min_unexpanded_round()
        if un is not None:
            candidates.append(un)
        return min(candidates) if candidates else 0

    def _next_due_round(self, after: int) -> int | None:
        """Earliest round not before ``after`` that has outstanding work."""
        due = []
        for value in (self.store.min_mailbox_round(), self.store.min_unexpanded_round()):
            if value is not None and value > after:
                due.append(value)
        return min(due) if due else None

    # -- scheduling shared by both policies --------------------------------

    def _has_work(self, part: int, round_no: int) -> bool:
        if self.store.mailbox_pairs_upto(round_no, part):
            return True
        return bool(self.store.pending_owned(part, self.graph.partitioner.owner, max_round=round_no))

    def _submit(self, executor, part: int, round_no: int):
        if self.chaos.kill_coordinator_after is not None and self.attempts >= self.chaos.kill_coordinator_after:
            raise _CoordinatorKilled()
        self.attempts += 1
        crash = self.chaos.consume_crash(round_no, part)
        lose = self.chaos.consume_lost_mailbox(round_no, part)
        delay = self.chaos.delay(part, round_no)
        return executor.submit(
            _run_worker_attempt, self._graph_dict, self.store.path,
            part, round_no, crash, lose, delay,
        )

    def _run_round(self, round_no: int, *, policy: str, executor) -> RoundReport:
        if policy == "strict":
            return self._strict_round(round_no, executor)
        if policy == "lead":
            return self._lead_round(round_no, executor)
        raise ValueError(f"unknown policy {policy!r}")

    # -- strict barrier ----------------------------------------------------

    def _strict_round(self, round_no: int, executor) -> RoundReport:
        start = time.perf_counter()
        ready = [p for p in range(self.n_parts) if self._has_work(p, round_no)]
        results = self._dispatch_with_retry(ready, round_no, executor)
        for result in results:
            if result.status == "commit":
                self.local_round[result.part] = max(self.local_round[result.part], round_no)
        slowest = max((r.seconds for r in results), default=0.0)
        stragglers = sorted({r.part for r in results if len(results) > 1 and slowest and r.seconds >= slowest * 0.5})
        return RoundReport(
            round_no=round_no, results=results,
            wall_seconds=time.perf_counter() - start,
            stragglers=stragglers, dispatched=len(ready),
        )

    def _dispatch_with_retry(self, ready: list[int], round_no: int, executor, retries: int = 3) -> list[AttemptResult]:
        """Barrier dispatch: retry partitions whose attempt was lost.

        A lost attempt is one that died before its commit; the ledger shows it
        as unexpanded work, so the retry is safe and its result belongs to the
        same barrier.  Both the failed and the successful attempt are kept in
        the report so the fault is visible.
        """
        results: list[AttemptResult] = []
        futures = [(p, self._submit(executor, p, round_no)) for p in ready]
        results.extend(self._collect(futures, round_no))
        attempts_left = retries
        while attempts_left > 0:
            lost = [r for r in results if r.status == "lost"]
            if not lost:
                break
            attempts_left -= 1
            retry_futures = [(r.part, self._submit(executor, r.part, round_no)) for r in lost]
            results.extend(self._collect(retry_futures, round_no))
        return results

    # -- barrier with local lead -------------------------------------------

    def _lead_round(self, round_no: int, executor) -> RoundReport:
        start = time.perf_counter()
        pending: dict[object, tuple[int, int]] = {}
        results: list[AttemptResult] = []
        lead_max: dict[int, int] = {}
        ready = [p for p in range(self.n_parts) if self._has_work(p, round_no)]
        dispatched = 0
        for part in ready:
            fut = self._submit(executor, part, round_no)
            pending[fut] = (part, round_no)
            dispatched += 1
        while pending:
            done, _ = cf.wait(list(pending.keys()), return_when=cf.FIRST_COMPLETED)
            for fut in done:
                part, rn = pending.pop(fut)
                result = fut.result()
                results.append(result)
                if result.status != "commit":
                    # In the lead policy a lost local attempt is re-dispatched
                    # for its own local round, bounded so a wedged partition
                    # cannot spin forever.
                    if self.lead_retries.get(part, 0) < 2:
                        self.lead_retries[part] = self.lead_retries.get(part, 0) + 1
                        fut3 = self._submit(executor, part, rn)
                        pending[fut3] = (part, rn)
                        dispatched += 1
                    continue
                self.local_round[part] = max(self.local_round[part], rn)
                nxt = rn + 1
                if self._local_only(part, nxt):
                    lead_max[part] = max(lead_max.get(part, 0), nxt - round_no)
                    fut2 = self._submit(executor, part, nxt)
                    pending[fut2] = (part, nxt)
                    dispatched += 1
        slowest = max((r.seconds for r in results), default=0.0)
        stragglers = sorted({r.part for r in results if len(results) > 1 and slowest and r.seconds >= slowest * 0.5})
        return RoundReport(
            round_no=round_no, results=results,
            wall_seconds=time.perf_counter() - start,
            stragglers=stragglers, lead_max=lead_max, dispatched=dispatched,
        )

    def _local_only(self, part: int, round_no: int) -> bool:
        """True iff ``part`` has work due at ``round_no`` it can start now.

        Work here is either mail due through ``round_no`` or a pair it owns
        accepted no later than ``round_no``.  Mail tagged for a later round is
        durable but not due yet, so it is left alone -- the barrier still holds
        for the destination; the lead is only over partitions that have nothing
        to do.
        """
        return self._has_work(part, round_no)

    # -- result collection -------------------------------------------------

    def _collect(self, futures: list[tuple[int, object]], round_no: int) -> list[AttemptResult]:
        out: list[AttemptResult] = []
        for part, fut in futures:
            try:
                out.append(fut.result())
            except _CoordinatorKilled:
                raise
            except BaseException as exc:  # executor-level failure
                self.store.mark_lost(round_no, part, note=f"executor: {exc}")
                out.append(AttemptResult(part=part, round_no=round_no, status="lost",
                                         error=f"{type(exc).__name__}: {exc}",
                                         note=f"{type(exc).__name__}: {exc}"))
        return out
