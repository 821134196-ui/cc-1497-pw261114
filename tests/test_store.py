"""Tests for the durable state contract: atomic attempts, ledger, invariants."""

import os
import sqlite3

import pytest

from closure_engine.graph import build_scenario
from closure_engine.store import Store


@pytest.fixture()
def graph():
    return build_scenario("chain", n_partitions=3, n=8)


@pytest.fixture()
def store(tmp_path):
    with Store(tmp_path / "state.db") as s:
        yield s


def test_seed_installs_pairs_and_mailbox(graph, store):
    store.seed_edges(graph.edges, graph.partitioner.owner)
    assert store.closure_size() == len(graph.edges)
    # Every base pair is pointwise-delivered to its destination's partition.
    rows = store.mailbox_rows()
    assert len(rows) == len(graph.edges)
    for round_no, part, x, y in rows:
        assert round_no == 0
        assert part == graph.partitioner.owner(y)
    # Seeding alone is not settled: nothing has been expanded yet.
    assert any("unexpanded" in p for p in store.invariants())
    assert not any("unknown pair" in p for p in store.invariants())


def test_seed_is_idempotent(graph, store):
    first = store.seed_edges(graph.edges, graph.partitioner.owner)
    second = store.seed_edges(graph.edges, graph.partitioner.owner)
    assert first == len(graph.edges)
    assert second == 0
    assert store.closure_size() == len(graph.edges)


def test_failed_commit_leaves_nothing(graph, store):
    """A transaction that raises after staging rows must roll all of them back."""
    store.seed_edges(graph.edges, graph.partitioner.owner)
    before = (store.closure_size(), store.mailbox_count())
    with pytest.raises(RuntimeError):
        with store._write() as c:
            c.execute("INSERT INTO pairs (x, y, round, expanded) VALUES ('a','b',1,0)")
            c.execute("INSERT INTO mailbox (round, part, x, y, producer) VALUES (1,0,'a','b',0)")
            raise RuntimeError("boom")
    assert (store.closure_size(), store.mailbox_count()) == before
    assert store.integrity_check() == "ok"


def test_open_attempt_is_recoverable(graph, store):
    store.seed_edges(graph.edges, graph.partitioner.owner)
    store.begin_attempt(0, 0, "w0")
    assert store.open_attempts() == [(0, 0)]
    store.mark_lost(0, 0, note="restart")
    assert store.open_attempts() == []
    assert store.attempt_status(0, 0) == "lost"


def test_survives_process_kill(tmp_path, graph):
    """Rows committed before a hard process exit are visible to a fresh store."""
    db = tmp_path / "crash.db"
    store = Store(db)
    store.seed_edges(graph.edges, graph.partitioner.owner)
    store.begin_attempt(0, 0, "w0")
    graph  # keep fixture alive
    pid = os.fork()
    if pid == 0:
        # Child commits one pair then dies without closing cleanly.
        try:
            with store._write() as c:
                c.execute("INSERT INTO pairs (x, y, round, expanded) VALUES ('p','q',1,0)")
                c.execute("INSERT INTO mailbox (round, part, x, y, producer) VALUES (1,0,'p','q',0)")
                c.execute("UPDATE rounds SET status='commit' WHERE round=0 AND part=0")
            os._exit(0)
        finally:
            os._exit(1)
    _, status = os.waitpid(pid, 0)
    assert os.WEXITSTATUS(status) == 0
    reopened = Store(db)
    assert ("p", "q") in reopened.closure()
    assert reopened.mailbox_count() == len(graph.edges) + 1
    reopened.close()
    store.close()


def test_wal_and_synchronous_are_enabled(store):
    assert store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    row = store.conn.execute("PRAGMA synchronous").fetchone()[0]
    # 2 == FULL
    assert row == 2


def test_invariants_detect_mailbox_without_pair(store):
    with store._write() as c:
        c.execute("INSERT INTO mailbox (round, part, x, y, producer) VALUES (0, 0, 'a', 'b', 0)")
    problems = store.invariants()
    assert any("unknown pair" in p for p in problems)


def test_repair_mailbox_restores_lost_rows(store):
    store.seed_edges([("a", "b"), ("b", "c")], lambda n: 0)
    dropped = store.drop_mailbox(round_no=0, part=0)
    assert dropped == 2
    assert store.mailbox_count() == 0
    repaired = store.repair_mailbox(0, 0, [("a", "b"), ("b", "c")], producer=0)
    assert repaired == 2
    assert store.mailbox_count() == 2


def test_digest_is_order_independent(store):
    store.seed_edges([("a", "b"), ("b", "a")], lambda n: 0)
    d1 = store.digest()
    with store._write() as c:
        c.execute("DELETE FROM pairs")
    store.seed_edges([("b", "a"), ("a", "b")], lambda n: 0)
    assert store.digest() == d1
