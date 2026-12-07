"""Multi-process execution: workers in real subprocesses against one state file."""

import concurrent.futures as cf
import multiprocessing as mp

import pytest

from closure_engine.coordinator import Coordinator
from closure_engine.graph import build_scenario
from closure_engine.harness import run_case
from closure_engine.reference import reference_closure
from closure_engine.store import Store


def _process_executor(max_workers: int):
    ctx = mp.get_context("spawn")
    return cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx)


@pytest.mark.parametrize("scenario", ["chain", "cycles", "mixed"])
def test_closure_matches_reference_with_process_workers(scenario):
    graph = build_scenario(scenario, n_partitions=4)
    store = Store(__import__("tempfile").mkdtemp() + "/pool.db")
    coordinator = Coordinator(graph, store, executor_factory=lambda: _process_executor(3))
    report = coordinator.run(policy="strict")
    try:
        assert report.status == "complete"
        assert store.closure() == reference_closure(graph)
        assert store.invariants() == []
    finally:
        store.close()


def test_process_workers_survive_a_crash(tmp_path):
    from closure_engine.coordinator import Chaos

    graph = build_scenario("mixed", n_partitions=4, seed=2)
    store = Store(tmp_path / "poolcrash.db")
    coordinator = Coordinator(
        graph, store,
        chaos=Chaos(crashes=[(1, 1)], lost_mailboxes=[(0, 2)]),
        executor_factory=lambda: _process_executor(3),
    )
    report = coordinator.run(policy="lead")
    try:
        assert report.status == "complete"
        assert store.closure() == reference_closure(graph)
        assert store.invariants() == []
    finally:
        store.close()


def test_workers_use_separate_connections(tmp_path):
    """The inline attempt path must not share a connection with the coordinator."""
    graph = build_scenario("layered", n_partitions=2)
    store = Store(tmp_path / "conn.db")
    coordinator = Coordinator(graph, store)
    report = coordinator.run(policy="strict")
    try:
        # If the worker shared the coordinator's connection, a transaction
        # boundary leak would show up as an open attempt.
        assert store.open_attempts() == []
        assert report.status == "complete"
    finally:
        store.close()
