# Distributed relation-closure engine

A partitioned transitive-closure engine with asynchronous, pointwise delivery,
round barriers, a local fast path, and recovery that reconstructs the work
front from durable state rather than from a recorded iteration number.

The input is a directed graph.  Base edges are partitioned by their source;
derived pairs are partitioned by their destination.  A worker owns one
partition, expands the pairs it owns against the base edges leaving their
destination, keeps results whose destination is still local on a fast path,
and delivers everything else point-by-point to the mailbox of the partition
that owns the destination.

Nothing in the correctness argument depends on process memory.  Every closure
pair, every pending pointwise delivery and every attempt is in SQLite; the
coordinator can be killed at any instant and restarted on the same file.

## Quick start

```bash
python -m closure_engine.cli run --scenario mixed --partitions 8 --policy lead --verify
python -m closure_engine.soak --faults            # matrix of scenarios + faults
pytest tests/                                     # 54 tests incl. real subprocesses
```

`run` accepts `--crashes ROUND:PART`, `--lost-mailbox ROUND:PART`, `--slow PART:SECONDS`
and `--kill-after N`, and prints a JSON report: per-round attempt results,
wall time per round, stragglers, local-lead depth, counters, and an
`integrity_check`.  Re-run against the same `--db` to resume an interrupted
execution.

## State model

| table | meaning |
|-------|---------|
| `pairs(x, y, round, expanded)` | the closure. `round` = round in which the pair was first accepted; `expanded` = its derivation set has been committed. |
| `mailbox(round, part, x, y, producer)` | pointwise delivery ledger: `(x, y)` is due on partition `part` in round `round`. |
| `rounds(round, part, status, attempt, ...)` | attempt journal: `open` / `commit` / `lost`. |
| `counters(key, value)` | additive engine counters used by the harness. |

One worker attempt is exactly one transaction.  It inserts new pairs, marks
expanded pairs, writes the cross-partition mailbox rows and flips the attempt
to `commit` together.  A crash before the commit leaves no observable effect;
a crash after it leaves a complete propagation.  `synchronous=FULL`, WAL.

## Recovery

The naive recovery scheme records "round *R* is done" and resumes at *R+1*.  It
loses two kinds of in-flight work:

* a pair accepted in round *R* whose expansion never committed — invisible to
  the round counter, visible as `expanded=0`;
* a delivery produced in round *R* but never absorbed by its destination —
  invisible to the round counter, visible as a `mailbox` row.

The coordinator therefore keeps no durable round counter.  On startup it
derives the first round with outstanding work from `MIN(mailbox.round)` and
`MIN(pairs.round WHERE expanded=0)`, marks leftover `open` attempts `lost`
(nothing of theirs was committed), and re-dispatches.  `PartitionWorker.due_rows`
unions *all mail due through this round* with *all unexpanded pairs this
partition owns*, so a lost mailbox row and a stranded propagation are picked
up independently.  A lost result carrier costs re-expansion at worst, never a
missing relation, because the sink that was supposed to receive it re-derives
it.

`tests/test_recovery.py` exercises exactly these cases: coordinator death
mid-run, lost mailbox rows, a crashed worker, and a deliberately corrupted
ledger (expanded markers cleared, inbox wiped) that still converges.

## Round barrier vs local lead

* `strict`: every partition runs round *r*, the coordinator waits for all of
  them, then advances.  A hot destination lives on one partition, so the
  whole burst of pairs converging there is that partition's long tail; everyone
  else idles at the barrier.  Reported per round as `wall_seconds`, `stragglers`.
* `lead`: when a partition's inbox is empty through round *r* and it still
  owns unexpanded pairs accepted at or before *r*, it may immediately take its
  next local round instead of waiting.  Mail tagged for a later round is
  durable but not due, so the barrier still bounds *cross-partition* propagation
  — only purely local work runs ahead.  `lead_max[part]` is how many rounds
  ahead that partition got.  The global run ends only when the *whole* front
  is empty.

Correctness does not rely on the round order: expansion of `(x, y)` reads the
static base edges leaving `y`, so a pair's complete derivation set is
available the first time it is expanded, and ownership makes cross-partition
results immutable until their destination absorbs them.  Both policies reach
the same fixed point — asserted in `test_lead_finds_the_same_fixed_point_as_the_barrier`.

A first scheduling-level cut of the benchmark (5 partitions, `cross_hotspot`,
one partition artificially slow) shows the shape this targets: strict spent
28 wall-clock rounds and paid the straggler delay in every one; lead finished
in a single global round with partitions running up to 27 local rounds ahead
of the barrier, with identical closure size and digest.

## Pointwise delivery and duplicate cost

Cross-partition discovery writes one durable `mailbox` row per relation
(`deliveries_cross`); local discovery takes the fast path (`deliveries_local`).
Duplicates are suppressed at every level and counted
(`duplicates_suppressed`, `duplicate_ratio = dups / pairs_discovered`):

* within an attempt, a pair reached along several paths is expanded once;
* across attempts, an already-expanded pair is never re-expanded;
* a delivery for a pair its destination already expanded is consumed as a
  stale row, not re-expanded.

`pairs_discovered + base_edges == |C|` always holds, so no relation is stored
twice; duplicate cost is work absorbed, not state kept.

## Layout

```
closure_engine/graph.py        graph, deterministic partitioner, scenarios
closure_engine/reference.py    O(n^3) fixpoint oracle + single-process worklist
closure_engine/store.py        SQLite schema, atomic attempt commit, invariants
closure_engine/worker.py       per-partition attempt: expand, fast path, deliver
closure_engine/coordinator.py  barrier / lead scheduling, recovery, chaos knobs
closure_engine/harness.py      run + verdict against the oracle
closure_engine/soak.py         scenario matrix benchmark
closure_engine/cli.py          run / generate
```
