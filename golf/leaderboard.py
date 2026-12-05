"""Kernel Golf leaderboard, stored in SQLite.

Every accepted submission is kept (so replays stay linkable), and the board
shows each player's best time per challenge. Times are medians of 20
uninstrumented runs measured by the checker, never self-reported.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    challenge   TEXT    NOT NULL,
    name        TEXT    NOT NULL,
    source      TEXT    NOT NULL,
    source_hash TEXT    NOT NULL,
    time_ms     REAL    NOT NULL,
    spread_lo   REAL,
    spread_hi   REAL,
    speedup     REAL,
    trace       TEXT,
    created     REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS by_challenge ON submissions (challenge, time_ms);
"""


@dataclass
class Entry:
    id: int
    rank: int
    challenge: str
    name: str
    time_ms: float
    spread_ms: tuple[float, float] | None
    speedup: float | None
    trace: str | None
    created: float

    def to_dict(self) -> dict:
        return asdict(self)


class Leaderboard:
    def __init__(self, path: Path | str = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def submit(self, challenge: str, name: str, source: str, time_ms: float,
               spread_ms: tuple[float, float] | None = None, speedup: float | None = None,
               trace: str | None = None) -> int:
        """Record an accepted run and return the player's rank on that challenge."""
        lo, hi = spread_ms if spread_ms else (None, None)
        self.db.execute(
            "INSERT INTO submissions (challenge, name, source, source_hash, time_ms, spread_lo, spread_hi,"
            " speedup, trace, created) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (challenge, name, source, hashlib.sha256(source.encode()).hexdigest()[:16], time_ms,
             lo, hi, speedup, trace, time.time()),
        )
        self.db.commit()
        return next(e.rank for e in self.top(challenge, limit=10_000) if e.name == name)

    def top(self, challenge: str, limit: int = 50) -> list[Entry]:
        """Best submission per player, fastest first. Ties go to whoever got there first."""
        rows = self.db.execute(
            """
            SELECT * FROM submissions s
            WHERE challenge = ? AND id = (
                SELECT id FROM submissions t
                WHERE t.challenge = s.challenge AND t.name = s.name
                ORDER BY time_ms, created LIMIT 1)
            ORDER BY time_ms, created LIMIT ?
            """,
            (challenge, limit),
        ).fetchall()
        return [self._entry(r, i + 1) for i, r in enumerate(rows)]

    def get(self, entry_id: int) -> tuple[Entry, str] | None:
        """One submission and its source, for the replay page."""
        r = self.db.execute("SELECT * FROM submissions WHERE id = ?", (entry_id,)).fetchone()
        if r is None:
            return None
        faster = self.db.execute(
            "SELECT COUNT(DISTINCT name) FROM submissions WHERE challenge = ? AND time_ms < ? AND name != ?",
            (r["challenge"], r["time_ms"], r["name"]),
        ).fetchone()[0]
        return self._entry(r, faster + 1), r["source"]

    def percentile(self, challenge: str, time_ms: float) -> float:
        """Share of players this time beats, for the Kernel Wrapped card ("top 3%")."""
        best = [e.time_ms for e in self.top(challenge, limit=10_000)]
        if not best:
            return 100.0
        return 100.0 * sum(t <= time_ms for t in best) / len(best)

    @staticmethod
    def _entry(r: sqlite3.Row, rank: int) -> Entry:
        spread = (r["spread_lo"], r["spread_hi"]) if r["spread_lo"] is not None else None
        return Entry(r["id"], rank, r["challenge"], r["name"], r["time_ms"], spread, r["speedup"],
                     r["trace"], r["created"])
