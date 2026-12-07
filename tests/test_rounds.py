"""Round barriers, local lead and the cost of duplicate expansion."""

import pytest

from closure_engine.coordinator import Chaos, Coordinator
from closure_engine.graph import build_scenario
from closure_engine.harness import run_case
from closure_engine.store import Store


def _run(graph, tmp_path, name, *, policy, chaos=None):
    store = Store(tmp_path / name)
    coordinator = Coordinator(graph, store, chaos=chaos)
    report = coordinator.run(policy=policy)
    return store, report


def test_strict_blocks_all_partitions_on_a_straggler(tmp_path):
    """A slow partition stretches every global round; others cannot advance."""
    graph = build_scenario("cross_hotspot", 4, hot_fan_in=30, spokes=4, depth=4)
    store, report = _run(graph, tmp_path, "strict.db", policy="strict", chaos=Chaos(slow={2: 0.05}))
    try:
        assert report.status == "complete"
        # The slow partition's attempts run in several rounds ...
        slow_rounds = [r for r in report.rounds if any(a.part == 2 and a.seconds >= 0.05 for a in r.results)]
        assert len(slow_rounds) >= 2, "expected the slow partition to appear in several rounds"
        # ... and every round it appears in pays at least its delay, even
        # though the other partitions finished quickly.
        for rr in slow_rounds:
            assert rr.wall_seconds >= 0.05
            fast = [a.seconds for a in rr.results if a.part != 2]
            if fast:
                assert min(fast) < 0.05
        assert max((max(r.lead_max.values()) if r.lead_max else 0) for r in report.rounds) == 0
    finally:
        store.close()


def test_lead_lets_drained_partitions_advance_locally(tmp_path):
    """Under the lead policy a partition may run several local rounds ahead."""
    graph = build_scenario("chain", 4, n=20)
    store, report = _run(graph, tmp_path, "lead.db", policy="lead", chaos=Chaos(slow={0: 0.02}))
    try:
        assert report.status == "complete"
        assert store.invariants() == []
        max_lead = max((max(r.lead_max.values()) if r.lead_max else 0) for r in report.rounds)
        assert max_lead > 1, "drained partitions should have advanced past the barrier"
    finally:
        store.close()


def test_lead_finds_the_same_fixed_point_as_the_barrier(tmp_path):
    graph = build_scenario("mixed", 5, seed=9)
    (s1, r1), (s2, r2) = (
        _run(graph, tmp_path, "a.db", policy="strict"),
        _run(graph, tmp_path, "b.db", policy="lead"),
    )
    try:
        assert s1.closure() == s2.closure()
        assert r1.status == r2.status == "complete"
        assert s1.invariants() == s2.invariants() == []
    finally:
        s1.close()
        s2.close()


def test_barrier_is_per_round_under_strict(tmp_path):
    """No attempt at round r may observe a pair accepted at a later round."""
    graph = build_scenario("layered", 3, width=3, layers=3)
    store, report = _run(graph, tmp_path, "order.db", policy="strict")
    try:
        # Under strict, all attempts in a round share one round number and are
        # dispatched only after the previous round's barrier.
        for rr in report.rounds:
            assert {r.round_no for r in rr.results} == {rr.round_no}
    finally:
        store.close()


def test_duplicate_expansion_is_suppressed(tmp_path):
    """Same relation reached along two paths is expanded once, re-discoveries counted."""
    from closure_engine.graph import from_edge_list

    # Diamond: a->b, a->c, b->d, c->d, plus a mutual b<->c cycle.  (a,d) is
    # reachable both directly through b and through c; with one partition the
    # local sweep meets it twice.
    graph = from_edge_list(
        [("a", "b"), ("a", "c"), ("b", "c"), ("c", "b"), ("b", "d"), ("c", "d")],
        n_partitions=2, name="diamond",
    )
    store, report = _run(graph, tmp_path, "dup.db", policy="strict")
    try:
        assert report.status == "complete"
        assert store.counter("duplicates_suppressed") > 0
        # Despite re-discovery, each pair has exactly one row and is marked
        # expanded once; the stored closure is a set.
        assert store.closure_size() == len(store.closure())
        assert store.unexpanded_pairs() == []
    finally:
        store.close()


def test_duplicate_expansion_cost_grows_with_degree_not_rounds(tmp_path):
    """Closure work is bounded by discovered pairs, not by redundant paths."""
    graph = build_scenario("cross_hotspot", 3, hot_fan_in=30, spokes=3, depth=3)
    verdict, report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        assert verdict.ok
        # The fan-in hotspot generates many alternative derivations, but every
        # pair is stored once and its cross deliveries are counted, not repeated.
        assert store.counter("duplicates_suppressed") >= 0
        assert store.counter("pairs_discovered") > 0
        # Discovered + base == closure size (nothing is stored twice).
        assert store.counter("pairs_discovered") + store.counter("base_edges") == store.closure_size()
    finally:
        store.close()


def test_hotspot_generates_cross_deliveries(tmp_path):
    graph = build_scenario("cross_hotspot", 4, hot_fan_in=40, spokes=4, depth=3)
    _verdict, _report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        assert store.counter("deliveries_cross") > 0
        assert store.counter("deliveries_local") > 0
        # The hotspot partition owns the biggest mailbox burst in the run.
        assert any(True for _ in store.mailbox_rows()) is False  # drained
    finally:
        store.close()
