"""Correctness against the fixed point, across cycles, hotspots and partitions."""

import pytest

from closure_engine.coordinator import Chaos
from closure_engine.graph import build_scenario
from closure_engine.harness import run_case
from closure_engine.reference import reference_closure


SCENARIOS = ["chain", "cycles", "layered", "mixed", "cross_hotspot"]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("policy", ["strict", "lead"])
def test_closure_matches_reference(scenario, policy):
    graph = build_scenario(scenario, n_partitions=4)
    verdict, report, store = run_case(graph, policy=policy, verify_reference=True)
    try:
        assert verdict.ok, verdict.to_dict()
        assert report.status == "complete"
        assert store.closure() == reference_closure(graph)
        assert store.invariants() == []
        # Every pair is expanded exactly once, and the ledger is drained.
        assert store.unexpanded_pairs() == []
        assert store.mailbox_count() == 0
        assert store.integrity_check() == "ok"
    finally:
        store.close()


@pytest.mark.parametrize("parts", [1, 2, 3, 8])
def test_partition_count_does_not_change_the_closure(parts):
    graph = build_scenario("mixed", n_partitions=parts, seed=11)
    verdict, _report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        assert verdict.ok, verdict.to_dict()
    finally:
        store.close()


def test_single_partition_takes_only_local_fast_path():
    graph = build_scenario("layered", n_partitions=1)
    verdict, report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        assert verdict.ok
        # With one partition every delivery is local; nothing crosses a barrier.
        assert store.counter("deliveries_cross") == 0
        assert store.counter("deliveries_local") > 0
    finally:
        store.close()


def test_self_pairs_from_cycles_are_found():
    graph = build_scenario("cycles", n_partitions=5, n_parts=3, cycle_size=6)
    _verdict, _report, store = run_case(graph, policy="lead", verify_reference=True)
    try:
        for node in graph.nodes:
            assert (node, node) in store.closure()
    finally:
        store.close()


def test_hotspot_converges_then_propagates():
    graph = build_scenario("cross_hotspot", n_partitions=5, hot_fan_in=40, spokes=5, depth=4)
    _verdict, _report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        hot = graph.metadata["hot"]
        # Every feeder reaches the hotspot, and the hotspot reaches the tail.
        tail = [n for n in graph.nodes if n.startswith("tail")]
        for node in tail:
            for feeder in graph.nodes:
                if feeder.startswith("in"):
                    assert (feeder, node) in store.closure()
        assert (hot, tail[0]) in store.closure()
    finally:
        store.close()


def test_faults_do_not_change_the_fixed_point():
    graph = build_scenario("mixed", n_partitions=5, seed=3)
    chaos = Chaos(crashes=[(1, 2), (2, 4)], lost_mailboxes=[(0, 1), (3, 0), (2, 3)])
    verdict, _report, store = run_case(graph, policy="strict", chaos=chaos, verify_reference=True)
    try:
        assert verdict.ok, verdict.to_dict()
        assert store.invariants() == []
        # The injected faults are journaled, not hidden.  The rounds table keeps
        # one row per (round, part), so retries overwrite the lost marker; the
        # attempts_lost counter preserves the history.
        assert store.counter("attempts_lost") >= 2
    finally:
        store.close()


def test_lead_and_strict_agree_on_the_closure():
    graph = build_scenario("cross_hotspot", n_partitions=4, hot_fan_in=30, spokes=4, depth=3)
    _v1, _r1, strict = run_case(graph, policy="strict")
    _v2, _r2, lead = run_case(graph, policy="lead")
    try:
        assert strict.closure() == lead.closure()
        assert strict.digest() == lead.digest()
    finally:
        strict.close()
        lead.close()
