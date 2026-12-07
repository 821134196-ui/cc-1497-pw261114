"""Partition-local expansion worker.

A worker owns one partition of the *pair* relation.  Pairs are owned by their
destination; a pair ``(x, y)`` is expanded by joining the base edges that leave
``y``, and those edges are owned by the owner of their source ``y``.  Pair
ownership and edge ownership therefore line up, and every expansion is local.

Derived pairs whose destination is still on this partition take the **local
fast path**: they are expanded in place, in the same attempt, without waiting
for a round boundary.  Derived pairs owned by another partition are **delivered
pointwise** to that partition's mailbox -- one durable row per discovered
relation, written in the same transaction as the expansion.  They are not
expanded until the next round, which is what gives the round barrier its
meaning.

Duplicate suppression is explicit and counted.  A worker rebuilds the set of
already-expanded local pairs from the store on construction; any derived pair
in that set is a re-discovery and is neither re-expanded nor re-delivered.  On
the cross side, a pair that is already expanded at the destination is not
mailed again.  What remains -- mailbox rows consumed for a pair that a local
fast path already finished -- is still consumed, so the ledger settles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .graph import Graph, Pair


@dataclass
class AttemptResult:
    part: int
    round_no: int
    status: str                      # commit | lost
    expanded: int = 0
    new_local: int = 0
    new_cross: int = 0
    duplicates: int = 0
    local_fastpath: int = 0
    seconds: float = 0.0
    note: str = ""
    error: str | None = None


class PartitionWorker:
    def __init__(self, graph: Graph, part: int, store) -> None:
        self.graph = graph
        self.part = part
        self.store = store
        self.owner_of = graph.partitioner.owner
        # Base edges whose source is on this partition, indexed by source.
        self._edge_adj: dict[str, list[str]] = {}
        for u, v in graph.partition_edges(part):
            self._edge_adj.setdefault(u, []).append(v)
        for vals in self._edge_adj.values():
            vals.sort()
        # Pairs owned by this partition whose expansion is committed.  Only this
        # worker flips local pairs to expanded, so the set can be cached and
        # extended after every successful attempt.
        self._expanded_local: set[Pair] = {
            (r["x"], r["y"])
            for r in self.store.conn.execute(
                "SELECT x, y FROM pairs WHERE expanded=1"
            )
            if self.owner_of(r["y"]) == part
        }

    # -- planning ----------------------------------------------------------

    def due_rows(self, round_no: int) -> list[tuple[int, str, str]]:
        """Work this partition must do this round, as (due_round, x, y).

        The durable ledger decides, not the coordinator's bookkeeping: every
        mailbox row due through this round plus every still-unexpanded pair owned
        by the partition (accepted at or before this round).  A coordinator that
        only recorded an iteration number and then died would leave the second
        set behind; this union does not.  ``due_round`` is the mailbox round for
        mail and the pair's accepted round for pending work; it is what the
        commit deletes, so a row delivered for a future round is never consumed
        early.
        """
        rows: list[tuple[int, str, str]] = list(self.store.mailbox_pairs_upto(round_no, self.part))
        seen = {(x, y) for _rd, x, y in rows}
        for x, y, rd in self.store.pending_owned(self.part, self.owner_of, max_round=round_no):
            if (x, y) not in seen:
                rows.append((rd, x, y))
                seen.add((x, y))
        return rows

    def due_pairs(self, round_no: int) -> list[Pair]:
        return [(x, y) for _rd, x, y in self.due_rows(round_no)]

    def has_work(self, round_no: int) -> bool:
        if self.store.mailbox_pairs_upto(round_no, self.part):
            return True
        return bool(self.store.pending_owned(self.part, self.owner_of, max_round=round_no))

    # -- one attempt -------------------------------------------------------

    def run_attempt(self, round_no: int, *, crash_before_commit: bool = False, lose_own_mailbox: bool = False) -> AttemptResult:
        started = time.perf_counter()
        self.store.begin_attempt(round_no, self.part, owner=f"w{self.part}")
        try:
            due = self.due_rows(round_no)
            plan = self._plan(round_no, [(x, y) for _rd, x, y in due])
            if crash_before_commit:
                # Simulated process interruption before the transaction: the
                # transaction is rolled back by commit_attempt never running.
                raise _SimulatedCrash("worker interrupted before commit")
            delivery_round = round_no + 1
            counters = {
                "attempts": 1,
                "pairs_expanded": len(plan.expanded_now),
                "pairs_discovered": len(plan.new_local) + len(plan.new_cross),
                "deliveries_cross": len(plan.new_cross),
                "deliveries_local": plan.local_fastpath,
                "duplicates_suppressed": plan.duplicates,
            }
            self.store.commit_attempt(
                round_no,
                self.part,
                expanded_now=plan.expanded_now,
                new_local=plan.new_local,
                new_cross=plan.new_cross,
                consumed=due,
                delivery_round=delivery_round,
                counters=counters,
            )
            self._expanded_local.update(plan.expanded_now)
            self._expanded_local.update(plan.new_local)
            if lose_own_mailbox:
                # Result carrier lost after the commit: the pairs survive, the
                # pointwise rows this attempt produced do not.  Recovery is
                # expected to reconstruct them.
                dropped = self.store.drop_mailbox(round_no=delivery_round, part=self.part)
                return AttemptResult(
                    part=self.part, round_no=round_no, status="commit",
                    expanded=len(plan.expanded_now), new_local=len(plan.new_local),
                    new_cross=len(plan.new_cross), duplicates=plan.duplicates,
                    local_fastpath=plan.local_fastpath,
                    seconds=time.perf_counter() - started,
                    note=f"committed; simulated loss of {dropped} mailbox rows",
                )
            return AttemptResult(
                part=self.part, round_no=round_no, status="commit",
                expanded=len(plan.expanded_now), new_local=len(plan.new_local),
                new_cross=len(plan.new_cross), duplicates=plan.duplicates,
                local_fastpath=plan.local_fastpath,
                seconds=time.perf_counter() - started,
            )
        except BaseException as exc:  # noqa: BLE001 - journaled, not swallowed
            self.store.mark_lost(round_no, self.part, note=repr(exc))
            return AttemptResult(
                part=self.part, round_no=round_no, status="lost",
                seconds=time.perf_counter() - started,
                error=f"{type(exc).__name__}: {exc}",
                note=f"{type(exc).__name__}: {exc}",
            )

    # -- pure planning (no writes) ----------------------------------------

    def _plan(self, round_no: int, due: list[Pair]) -> "_Plan":
        states = self.store.pair_states(sorted(set(due)))
        expanded_now: list[Pair] = []
        duplicates = 0
        for pair in sorted(set(due)):
            state = states.get(pair)
            if state is not None and state[0]:
                duplicates += 1  # stale delivery for an already-expanded pair
            else:
                expanded_now.append(pair)

        # Local fast path: chase derived pairs while their destination stays
        # on this partition.  ``claimed`` prevents re-enqueueing within the
        # attempt; ``_expanded_local`` prevents re-expanding a pair whose
        # derivations were already committed by an earlier attempt.
        claimed: set[Pair] = set(expanded_now)
        frontier: list[Pair] = list(expanded_now)
        new_local: list[Pair] = []
        cross_candidates: set[Pair] = set()
        local_fastpath = 0
        while frontier:
            x, y = frontier.pop()
            for z in self._edge_adj.get(y, ()):
                cand = (x, z)
                if cand in claimed:
                    # Same relation reached along a second path in this attempt;
                    # it will be expanded once, at its first claim.
                    duplicates += 1
                    continue
                claimed.add(cand)
                if self.owner_of(z) == self.part:
                    if cand in self._expanded_local:
                        duplicates += 1  # re-discovery of a finished local pair
                        continue
                    new_local.append(cand)
                    local_fastpath += 1
                    frontier.append(cand)
                else:
                    cross_candidates.add(cand)

        # Cross side: a pair that already finished expanding at its destination
        # needs no delivery.  Check in one batch against the committed state.
        cross_states = self.store.pair_states(sorted(cross_candidates)) if cross_candidates else {}
        new_cross: list[tuple[str, str, int]] = []
        for x, y in sorted(cross_candidates):
            state = cross_states.get((x, y))
            if state is not None and state[0]:
                duplicates += 1
                continue
            new_cross.append((x, y, self.owner_of(y)))

        return _Plan(
            expanded_now=expanded_now,
            new_local=new_local,
            new_cross=new_cross,
            duplicates=duplicates,
            local_fastpath=local_fastpath,
        )


@dataclass
class _Plan:
    expanded_now: list[Pair]
    new_local: list[Pair]
    new_cross: list[tuple[str, str, int]]
    duplicates: int
    local_fastpath: int


class _SimulatedCrash(KeyboardInterrupt):
    """Crash marker raised inside an attempt; journaled as ``lost``."""
