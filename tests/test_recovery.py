"""Recovery: committed-but-unexpanded propagation and in-flight results."""

import pytest

from closure_engine.coordinator import Chaos, Coordinator
from closure_engine.graph import build_scenario
from closure_engine.harness import run_case
from closure_engine.reference import reference_closure, worklist_closure
from closure_engine.store import Store
from closure_engine.worker import PartitionWorker


@pytest.fixture()
def graph():
    return build_scenario("mixed", n_partitions=5, seed=5)


def test_coordinator_death_mid_run_is_resumable(graph, tmp_path):
    db = tmp_path / "resume.db"
    store = Store(db)
    first = Coordinator(graph, store, chaos=Chaos(kill_coordinator_after=9))
    report1 = first.run(policy="strict")
    # The run stops mid-flight with work still on disk.
    assert report1.status == "interrupted"
    assert store.unexpanded_pairs() or store.mailbox_count()
    store.close()

    # A brand-new coordinator has no round counter; it reconstructs from the
    # ledger alone.
    store = Store(db)
    second = Coordinator(graph, store)
    report2 = second.run(policy="strict")
    assert report2.status == "complete"
    assert store.closure() == reference_closure(graph)
    assert store.invariants() == []
    store.close()


def test_recording_only_round_numbers_would_lose_propagation(graph, tmp_path):
    """Simulate the naive failure mode and show the ledger repair restores it.

    After a committed propagation, mark the pair ``expanded=0`` and remove all
    mailbox rows (the state a round counter cannot see).  Recovery driven by
    ``expanded``/mailbox still reaches the fixed point.
    """
    verdict, _report, store = run_case(graph, policy="strict", verify_reference=True)
    try:
        assert verdict.ok
    finally:
        store.close()

    db = tmp_path / "naive.db"
    store = Store(db)
    Coordinator(graph, store)._ensure_seeded()
    store.close()
    store = Store(db)
    Coordinator(graph, store).run(policy="strict")
    assert store.closure() == reference_closure(graph)

    # Corrupt the bookkeeping the way a lost coordinator record would: several
    # expanded pairs lose their expanded marker, and the whole inbox vanishes.
    victim = sorted(store.closure())[:5]
    with store._write() as c:
        for x, y in victim:
            c.execute("UPDATE pairs SET expanded=0 WHERE x=? AND y=?", (x, y))
    store.drop_mailbox()
    store.close()

    store = Store(db)
    Coordinator(graph, store).run(policy="strict")
    assert store.closure() == reference_closure(graph)
    assert store.unexpanded_pairs() == []
    assert store.mailbox_count() == 0
    store.close()


def test_lost_result_carrier_is_repaired_from_committed_pairs(graph, tmp_path):
    """A worker commits pairs then its outgoing mailbox rows are lost."""
    db = tmp_path / "lost.db"
    store = Store(db)
    Coordinator(graph, store)._ensure_seeded()
    part = 0
    worker = PartitionWorker(graph, part, store)
    result = worker.run_attempt(0, lose_own_mailbox=True)
    assert result.status == "commit"
    assert "simulated loss" in result.note
    committed_round = result.round_no + 1
    # Its own deliveries are gone, but the pairs it accepted are durable.
    assert store.mailbox_pairs(committed_round, part) == []
    store.close()

    store = Store(db)
    Coordinator(graph, store).run(policy="strict")
    assert store.closure() == reference_closure(graph)
    assert store.invariants() == []
    store.close()


def test_crashed_attempt_is_retried_in_the_same_round(graph, tmp_path):
    store = Store(tmp_path / "crash.db")
    chaos = Chaos(crashes=[(0, 1)])
    coordinator = Coordinator(graph, store, chaos=chaos)
    report = coordinator.run(policy="strict")
    # The strict policy retries the lost partition after the barrier.
    statuses = [r.status for rr in report.rounds for r in rr.results if r.part == 1 and rr.round_no == 0]
    assert "lost" in statuses and "commit" in statuses
    assert store.closure() == reference_closure(graph)
    store.close()


def test_resume_round_uses_earliest_outstanding_work(graph, tmp_path):
    store = Store(tmp_path / "rr.db")
    Coordinator(graph, store)._ensure_seeded()
    assert store.min_mailbox_round() == 0
    store.drop_mailbox(round_no=0)
    assert store.min_unexpanded_round() == 0
    store.close()


def test_restart_on_fully_committed_db_is_a_noop(graph, tmp_path):
    db = tmp_path / "done.db"
    store = Store(db)
    Coordinator(graph, store).run(policy="strict")
    digest = store.digest()
    store.close()
    store = Store(db)
    second = Coordinator(graph, store)
    report = second.run(policy="strict")
    assert report.attempts == 0
    assert store.digest() == digest
    store.close()
