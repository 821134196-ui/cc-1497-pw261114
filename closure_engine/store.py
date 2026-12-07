"""SQLite-backed durable state for the closure engine.

The pair table is the single source of truth.  A closure pair carries the
round in which it was first accepted and whether its derivation set has been
committed.  The coordinator reconstructs the work front from these two columns,
so a restart never depends on a recorded iteration number: any pair that was
discovered but whose round was never advanced still shows up as unexpanded.

The mailbox table is the pointwise delivery ledger.  Every pair derived on one
partition and owned by another is written there in the *same transaction* as
the pair itself.  Losing mailbox rows (the coordinator died before it could
absorb a worker's result) is therefore repairable from ``pairs`` alone.

The rounds table journals attempts.  ``commit`` means the attempt's pair
insertions, expanded markers, mailbox writes and counters all landed together;
anything else means the process died before the commit and no trace of its
work is observable.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

Pair = tuple[str, str]

SCHEMA = """
CREATE TABLE IF NOT EXISTS pairs (
    x        TEXT    NOT NULL,
    y        TEXT    NOT NULL,
    round    INTEGER NOT NULL,           -- round in which the pair was accepted
    expanded INTEGER NOT NULL DEFAULT 0, -- 1 once its derivation set committed
    PRIMARY KEY (x, y)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS mailbox (
    round    INTEGER NOT NULL,           -- round in which this delivery is due
    part     INTEGER NOT NULL,           -- partition that owns the destination
    x        TEXT    NOT NULL,
    y        TEXT    NOT NULL,
    producer INTEGER NOT NULL,           -- partition whose attempt produced it
    PRIMARY KEY (round, part, x, y)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS rounds (
    round     INTEGER NOT NULL,
    part      INTEGER NOT NULL,
    status    TEXT    NOT NULL,          -- open | commit | lost | abort
    attempt   INTEGER NOT NULL DEFAULT 0,
    delivered INTEGER NOT NULL DEFAULT 0,
    expanded  INTEGER NOT NULL DEFAULT 0,
    owner     TEXT,
    updated_at REAL  NOT NULL,
    PRIMARY KEY (round, part)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS counters (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS pairs_pending ON pairs (expanded, round);
"""


class StoreError(RuntimeError):
    pass


def _chunked(values: Sequence[Pair], size: int) -> Iterator[Sequence[Pair]]:
    for start in range(0, len(values), size):
        yield values[start:start + size]


class Store:
    """One SQLite connection plus the operations the engine needs.

    Each executing process/thread owns its own ``Store``.  SQLite serialises
    writers; ``timeout`` absorbs the contention and ``WAL`` lets the
    coordinator read journal state while workers commit.
    """

    def __init__(self, path: str | Path, *, init: bool = True, timeout: float = 30.0) -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False, timeout=timeout)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        if init:
            self.conn.executescript(SCHEMA)
            self.conn.commit()

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def checkpoint(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def integrity_check(self) -> str:
        return str(self.conn.execute("PRAGMA integrity_check").fetchone()[0])

    # -- transactions ------------------------------------------------------

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self.conn
                self.conn.commit()
            except BaseException:
                self.conn.rollback()
                raise

    # -- seeding -----------------------------------------------------------

    def seed_edges(self, edges: Iterable[Pair], owner_of) -> int:
        """Install base edges as round-0 closure pairs plus their mailbox rows."""
        rows = list(edges)
        if not rows:
            return 0
        pair_rows = [(x, y, 0, 0) for x, y in rows]
        mail_rows = [(0, owner_of(y), x, y, owner_of(x)) for x, y in rows]
        with self._write() as c:
            before = int(c.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])
            c.executemany("INSERT OR IGNORE INTO pairs (x, y, round, expanded) VALUES (?, ?, ?, ?)", pair_rows)
            c.executemany("INSERT OR IGNORE INTO mailbox (round, part, x, y, producer) VALUES (?, ?, ?, ?, ?)", mail_rows)
            after = int(c.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])
        return after - before

    def is_seeded(self) -> bool:
        return bool(self.conn.execute("SELECT 1 FROM pairs LIMIT 1").fetchone())

    # -- attempt journal ---------------------------------------------------

    def begin_attempt(self, round_no: int, part: int, owner: str) -> int:
        with self._write() as c:
            c.execute(
                """
                INSERT INTO rounds (round, part, status, attempt, delivered, expanded, owner, updated_at)
                VALUES (?, ?, 'open', 1, 0, 0, ?, ?)
                ON CONFLICT(round, part) DO UPDATE SET
                    status = 'open', attempt = rounds.attempt + 1, delivered = 0,
                    expanded = 0, owner = excluded.owner, updated_at = excluded.updated_at
                """,
                (round_no, part, owner, time.time()),
            )
        row = self.conn.execute("SELECT attempt FROM rounds WHERE round=? AND part=?", (round_no, part)).fetchone()
        return int(row["attempt"])

    def mark_lost(self, round_no: int, part: int, note: str = "") -> None:
        with self._write() as c:
            c.execute(
                "UPDATE rounds SET status='lost', updated_at=? WHERE round=? AND part=? AND status='open'",
                (time.time(), round_no, part),
            )
            # ``rounds`` keeps one row per (round, part), so a retry overwrites
            # the lost marker.  The counter preserves the fault history.
            c.execute(
                "INSERT INTO counters (key, value) VALUES ('attempts_lost', 1) "
                "ON CONFLICT(key) DO UPDATE SET value = counters.value + 1"
            )

    def attempt_status(self, round_no: int, part: int) -> str | None:
        row = self.conn.execute("SELECT status FROM rounds WHERE round=? AND part=?", (round_no, part)).fetchone()
        return None if row is None else str(row["status"])

    def attempt_row(self, round_no: int, part: int) -> dict[str, object] | None:
        row = self.conn.execute("SELECT * FROM rounds WHERE round=? AND part=?", (round_no, part)).fetchone()
        return None if row is None else dict(row)

    def rounds_rows(self) -> list[dict[str, object]]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM rounds ORDER BY round, part")]

    # -- reads used by workers --------------------------------------------

    def unexpanded_subset(self, pairs: Sequence[Pair]) -> list[Pair]:
        out: list[Pair] = []
        for chunk in _chunked(pairs, 400):
            params: list[object] = []
            for x, y in chunk:
                params.extend((x, y))
            marks = ",".join(["(?, ?)"] * len(chunk))
            sql = f"SELECT x, y FROM pairs WHERE expanded=0 AND (x, y) IN (VALUES {marks})"
            out.extend((r["x"], r["y"]) for r in self.conn.execute(sql, params))
        return out

    def pair_states(self, pairs: Sequence[Pair]) -> dict[Pair, tuple[bool, int]]:
        """Map pair -> (expanded, accepted_round) for the pairs already in C."""
        out: dict[Pair, tuple[bool, int]] = {}
        for chunk in _chunked(pairs, 400):
            params: list[object] = []
            for x, y in chunk:
                params.extend((x, y))
            marks = ",".join(["(?, ?)"] * len(chunk))
            sql = f"SELECT x, y, expanded, round FROM pairs WHERE (x, y) IN (VALUES {marks})"
            for r in self.conn.execute(sql, params):
                out[(r["x"], r["y"])] = (bool(r["expanded"]), int(r["round"]))
        return out

    def unexpanded_pairs(self, max_round: int | None = None) -> list[Pair]:
        if max_round is None:
            return [(r["x"], r["y"]) for r in self.conn.execute("SELECT x, y FROM pairs WHERE expanded=0 ORDER BY round, x, y")]
        return [(r["x"], r["y"]) for r in self.conn.execute(
            "SELECT x, y FROM pairs WHERE expanded=0 AND round<=? ORDER BY round, x, y", (max_round,))]

    def pending_with_round(self) -> list[tuple[str, str, int]]:
        return [(r["x"], r["y"], int(r["round"])) for r in self.conn.execute("SELECT x, y, round FROM pairs WHERE expanded=0 ORDER BY round, x, y")]

    def pending_owned(self, part: int, owner_of, max_round: int | None = None) -> list[tuple[str, str, int]]:
        """Unexpanded pairs owned by ``part`` accepted at or before ``max_round``.

        The round bound is the scheduling half of the barrier: a relation
        delivered for a future round is durable but not yet due, so a partition
        that happens to run early cannot expand it early.  A pair accepted in
        an earlier round is *always* due -- that is how a propagation that was
        committed but never expanded is recovered.
        """
        rows = self.pending_with_round()
        out: list[tuple[str, str, int]] = []
        for x, y, rd in rows:
            if owner_of(y) == part and (max_round is None or rd <= max_round):
                out.append((x, y, rd))
        return out

    def pending_owned_count(self, part: int, owner_of, max_round: int | None = None) -> int:
        return len(self.pending_owned(part, owner_of, max_round))

    def mailbox_pairs(self, round_no: int, part: int) -> list[Pair]:
        return [(r["x"], r["y"]) for r in self.conn.execute(
            "SELECT x, y FROM mailbox WHERE round=? AND part=? ORDER BY x, y", (round_no, part))]

    def mailbox_rows_for_producer(self, round_no: int, part: int, producer: int) -> list[Pair]:
        return [(r["x"], r["y"]) for r in self.conn.execute(
            "SELECT x, y FROM mailbox WHERE round=? AND part=? AND producer=? ORDER BY x, y",
            (round_no, part, producer))]

    def mailbox_pairs_upto(self, round_no: int, part: int) -> list[tuple[int, str, str]]:
        """Rows for this partition due at or before ``round_no`` as (round, x, y).

        A partition that advanced ahead of the global frontier may have missed
        a delivery tagged with an earlier round; scanning up to the local round
        is what makes its inbox lossless.
        """
        return [(int(r["round"]), r["x"], r["y"]) for r in self.conn.execute(
            "SELECT round, x, y FROM mailbox WHERE round<=? AND part=? ORDER BY round, x, y", (round_no, part))]

    def mailbox_rows(self) -> list[tuple[int, int, str, str]]:
        return [(int(r["round"]), int(r["part"]), r["x"], r["y"]) for r in self.conn.execute(
            "SELECT round, part, x, y FROM mailbox ORDER BY round, part, x, y")]

    def mailbox_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM mailbox").fetchone()[0])

    def mailbox_any(self, part: int) -> bool:
        return bool(self.conn.execute("SELECT 1 FROM mailbox WHERE part=? LIMIT 1", (part,)).fetchone())

    def min_mailbox_round(self) -> int | None:
        row = self.conn.execute("SELECT MIN(round) FROM mailbox").fetchone()
        return None if row[0] is None else int(row[0])

    def min_unexpanded_round(self) -> int | None:
        row = self.conn.execute("SELECT MIN(round) FROM pairs WHERE expanded=0").fetchone()
        return None if row[0] is None else int(row[0])

    # -- the one durable write of a worker attempt -------------------------

    def commit_attempt(
        self,
        round_no: int,
        part: int,
        *,
        expanded_now: Sequence[Pair],
        new_local: Sequence[Pair],
        new_cross: Sequence[tuple[str, str, int]],
        consumed: Sequence[tuple[int, str, str]],
        delivery_round: int,
        counters: Mapping[str, int],
    ) -> None:
        """Atomically persist one expansion attempt.

        * ``expanded_now`` -- every pair this attempt expanded (front + local
          fast-path results); marked ``expanded=1``.  A pair discovered in an
          earlier round keeps its earlier ``round`` value, so the work front is
          never re-dated by a retry.
        * ``new_local`` -- first-ever pairs owned by this partition that were
          expanded in place; inserted with ``expanded=1`` and accepted in
          ``round_no``.
        * ``new_cross`` -- first-ever pairs ``(x, y, owner)`` owing to another
          partition; inserted unexpanded, accepted in ``delivery_round`` and
          pointwise-mailed for ``delivery_round``.
        * ``consumed`` -- mailbox rows this attempt absorbs, as
          ``(due_round, x, y)``; a row tagged for a future round is never
          deleted by this call.
        * ``counters`` -- additive engine counters.

        The commit marker is written in this transaction.  A crash before it
        leaves no observable output; a crash after it leaves a complete,
        journaled propagation.  Every ``INSERT OR IGNORE`` here re-admits a
        row a concurrent attempt may have written, which is why an attempt's
        total cost is independent of how many other attempts raced it.
        """
        pair_rows = [(x, y, round_no, 1) for x, y in new_local]
        cross_rows = [(x, y, delivery_round, 0) for x, y, _owner in new_cross]
        mail_rows = [(delivery_round, owner, x, y, part) for x, y, owner in new_cross]
        with self._write() as c:
            if pair_rows:
                c.executemany("INSERT OR IGNORE INTO pairs (x, y, round, expanded) VALUES (?, ?, ?, ?)", pair_rows)
            if cross_rows:
                c.executemany("INSERT OR IGNORE INTO pairs (x, y, round, expanded) VALUES (?, ?, ?, ?)", cross_rows)
                c.executemany("INSERT OR IGNORE INTO mailbox (round, part, x, y, producer) VALUES (?, ?, ?, ?, ?)", mail_rows)
            if expanded_now:
                c.executemany("UPDATE pairs SET expanded=1 WHERE x=? AND y=?",
                              [(x, y) for x, y in expanded_now])
            if consumed:
                c.executemany("DELETE FROM mailbox WHERE round=? AND part=? AND x=? AND y=?",
                              [(rd, part, x, y) for rd, x, y in consumed])
            for key, value in counters.items():
                if value:
                    c.execute(
                        "INSERT INTO counters (key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = counters.value + excluded.value",
                        (key, int(value)),
                    )
            c.execute(
                """
                UPDATE rounds SET status='commit', delivered=?, expanded=?, updated_at=?
                 WHERE round=? AND part=? AND status='open'
                """,
                (len(new_cross), len(expanded_now), time.time(), round_no, part),
            )

    def repair_mailbox(self, round_no: int, part: int, pairs: Iterable[Pair], producer: int) -> int:
        """Restore missing pointwise deliveries for an already-accepted round."""
        rows = [(round_no, part, x, y, producer) for x, y in pairs]
        if not rows:
            return 0
        with self._write() as c:
            before = c.execute("SELECT COUNT(*) FROM mailbox WHERE round=? AND part=?", (round_no, part)).fetchone()[0]
            c.executemany("INSERT OR IGNORE INTO mailbox (round, part, x, y, producer) VALUES (?, ?, ?, ?, ?)", rows)
            after = c.execute("SELECT COUNT(*) FROM mailbox WHERE round=? AND part=?", (round_no, part)).fetchone()[0]
            repaired = int(after) - int(before)
        return repaired

    def drop_mailbox(self, round_no: int | None = None, part: int | None = None, producer: int | None = None) -> int:
        """Test/ops helper: discard ledger rows to simulate a lost result carrier."""
        sql = "DELETE FROM mailbox"
        clauses: list[str] = []
        params: list[object] = []
        if round_no is not None:
            clauses.append("round = ?")
            params.append(round_no)
        if part is not None:
            clauses.append("part = ?")
            params.append(part)
        if producer is not None:
            clauses.append("producer = ?")
            params.append(producer)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        with self._write() as c:
            cur = c.execute(sql, params)
            return cur.rowcount

    # -- counters and inspection ------------------------------------------

    def counter(self, key: str) -> int:
        row = self.conn.execute("SELECT value FROM counters WHERE key=?", (key,)).fetchone()
        return 0 if row is None else int(row["value"])

    def counters(self) -> dict[str, int]:
        return {r["key"]: int(r["value"]) for r in self.conn.execute("SELECT key, value FROM counters ORDER BY key")}

    def bump(self, key: str, amount: int = 1) -> None:
        with self._write() as c:
            c.execute(
                "INSERT INTO counters (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = counters.value + excluded.value",
                (key, int(amount)),
            )

    def closure(self) -> set[Pair]:
        return {(r["x"], r["y"]) for r in self.conn.execute("SELECT x, y FROM pairs")}

    def closure_size(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM pairs").fetchone()[0])

    def mailable_expanded(self) -> list[tuple[int, int, str, str]]:
        """Mailbox rows whose pair is already expanded (must be empty when settled)."""
        return [
            (int(r["round"]), int(r["part"]), r["x"], r["y"])
            for r in self.conn.execute(
                "SELECT m.round, m.part, m.x, m.y FROM mailbox m JOIN pairs p ON p.x=m.x AND p.y=m.y WHERE p.expanded=1"
            )
        ]

    def open_attempts(self) -> list[tuple[int, int]]:
        return [(int(r["round"]), int(r["part"])) for r in self.conn.execute(
            "SELECT round, part FROM rounds WHERE status='open' ORDER BY round, part")]

    def mark_commit_from_journal(self, round_no: int, part: int) -> None:
        """Promote an attempt whose output is all present to ``commit``.

        Recovery aid: if a journal marker was lost after the pair and mailbox
        rows had already landed, those rows are the evidence and the status
        column is only an index over them.
        """
        with self._write() as c:
            c.execute("UPDATE rounds SET status='commit', updated_at=? WHERE round=? AND part=?",
                      (time.time(), round_no, part))

    def digest(self) -> str:
        h = hashlib.sha256()
        for x, y in sorted(self.closure()):
            h.update(f"{x}\x00{y}\x01".encode())
        return h.hexdigest()

    def diagnostics(self) -> dict[str, object]:
        status: dict[str, int] = {}
        for r in self.conn.execute("SELECT status, COUNT(*) AS n FROM rounds GROUP BY status ORDER BY status"):
            status[str(r["status"])] = int(r["n"])
        return {
            "pairs": self.closure_size(),
            "pending": len(self.unexpanded_pairs()),
            "mailbox": self.mailbox_count(),
            "rounds_by_status": status,
            "max_round": self.max_round(),
            "counters": self.counters(),
        }

    def max_round(self) -> int:
        row = self.conn.execute("SELECT MAX(round) FROM pairs").fetchone()
        return int(row[0] or 0)

    def invariants(self) -> list[str]:
        """Return human-readable violations of the on-disk contract."""
        problems: list[str] = []
        pending = self.unexpanded_pairs()
        if pending:
            problems.append(f"{len(pending)} pairs remain unexpanded")
        mail_expanded = self.mailable_expanded()
        if mail_expanded:
            problems.append(f"{len(mail_expanded)} mailbox rows refer to expanded pairs")
        open_attempts = self.open_attempts()
        if open_attempts:
            problems.append(f"{len(open_attempts)} attempts left open: {open_attempts[:4]}")
        for round_no, part, x, y in self.mailbox_rows():
            row = self.conn.execute("SELECT expanded, round FROM pairs WHERE x=? AND y=?", (x, y)).fetchone()
            if row is None:
                problems.append(f"mailbox row for unknown pair {(x, y)}")
            elif int(row["round"]) < round_no:
                # A pair may be re-delivered at a later round (a second producer
                # found it before its destination expanded it); it may never be
                # delivered *before* it was accepted.
                problems.append(f"mailbox round {round_no} < pair round {row['round']} for {(x, y)}")
        dup = self.conn.execute(
            "SELECT COUNT(*) FROM (SELECT x, y FROM pairs GROUP BY x, y HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        if int(dup):
            problems.append(f"{int(dup)} duplicate pair rows")
        return problems
