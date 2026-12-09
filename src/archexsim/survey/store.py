"""SQLite storage. Stores exactly the fields listed in the survey spec §4.1:

sessions:  session_id (random UUID), block_id, block_version, seed, consent,
           consent_version, role, experience (or NULL = no answer), viewport
           bucket, started_at / finished_at rounded to the minute, completed.
screens:   the session's screen plan (order, left/right placement, row order).
judgments: session_id, screen_idx (presentation order), item_id, type, cond_id,
           row_pos, left_cand, choice (candidate index "0"/"1" or "cant_tell"),
           dwell_ms.

Not stored: IP address, user agent, cookies, names, e-mail, free text.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path

from .blocks import Screen

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, block_id TEXT NOT NULL, block_version TEXT NOT NULL,
  seed INTEGER NOT NULL, consent INTEGER NOT NULL, consent_version TEXT NOT NULL,
  role TEXT, experience TEXT, viewport TEXT,
  started_at TEXT NOT NULL, finished_at TEXT, completed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS screens (
  session_id TEXT NOT NULL, screen_idx INTEGER NOT NULL, item_id TEXT NOT NULL,
  type TEXT NOT NULL, left_cand INTEGER NOT NULL, row_order TEXT NOT NULL,
  PRIMARY KEY (session_id, screen_idx)
);
CREATE TABLE IF NOT EXISTS judgments (
  session_id TEXT NOT NULL, screen_idx INTEGER NOT NULL, item_id TEXT NOT NULL,
  type TEXT NOT NULL, cond_id TEXT NOT NULL, row_pos INTEGER NOT NULL,
  left_cand INTEGER NOT NULL, choice TEXT NOT NULL, dwell_ms INTEGER,
  PRIMARY KEY (session_id, screen_idx, cond_id)
);
"""


def minute_now() -> str:
    return datetime.now(timezone.utc).replace(second=0, microsecond=0).isoformat(timespec="minutes")


class AlreadyAnswered(Exception):
    pass


def _locked(fn):
    """One shared connection, used by one thread at a time (FastAPI runs handlers in a pool)."""

    @wraps(fn)
    def wrapper(self, *a, **kw):
        with self._lock:
            return fn(self, *a, **kw)

    return wrapper


class SurveyStore:
    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    # --- block assignment: fewest completed sessions first, then fewest started
    @_locked
    def pick_block(self, block_ids: list[str]) -> str:
        stats = {b: (0, 0) for b in block_ids}
        for b, done, started in self.db.execute(
                "SELECT block_id, SUM(completed), COUNT(*) FROM sessions GROUP BY block_id"):
            if b in stats:
                stats[b] = (done or 0, started)
        return min(block_ids, key=lambda b: (stats[b][0], stats[b][1], b))

    @_locked
    def create(self, session_id: str, block_id: str, block_version: str, seed: int,
               consent_version: str, role: str | None, experience: str | None,
               viewport: str | None, screens: list[Screen]) -> None:
        self.db.execute("BEGIN")
        self.db.execute(
            "INSERT INTO sessions (session_id, block_id, block_version, seed, consent, consent_version,"
            " role, experience, viewport, started_at) VALUES (?,?,?,?,1,?,?,?,?,?)",
            (session_id, block_id, block_version, seed, consent_version, role, experience,
             viewport, minute_now()))
        self.db.executemany(
            "INSERT INTO screens VALUES (?,?,?,?,?,?)",
            [(session_id, s.idx, s.item_id, s.type, s.left_cand, json.dumps(s.row_order)) for s in screens])
        self.db.execute("COMMIT")

    @_locked
    def session(self, session_id: str) -> dict | None:
        cur = self.db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,))
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    @_locked
    def screen(self, session_id: str, idx: int) -> Screen | None:
        r = self.db.execute("SELECT screen_idx,item_id,type,left_cand,row_order FROM screens "
                            "WHERE session_id=? AND screen_idx=?", (session_id, idx)).fetchone()
        return Screen(r[0], r[1], r[2], r[3], json.loads(r[4])) if r else None

    @_locked
    def n_screens(self, session_id: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM screens WHERE session_id=?", (session_id,)).fetchone()[0]

    @_locked
    def next_idx(self, session_id: str) -> int:
        r = self.db.execute("SELECT MAX(screen_idx) FROM judgments WHERE session_id=?", (session_id,)).fetchone()
        return 0 if r[0] is None else r[0] + 1

    @_locked
    def save_screen(self, session_id: str, s: Screen, choices: dict[str, str], dwell_ms: int | None) -> bool:
        """Store all rows of one screen. Returns True when the session is now complete."""
        if s.idx != self.next_idx(session_id):
            raise AlreadyAnswered(s.idx)
        self.db.execute("BEGIN")
        self.db.executemany(
            "INSERT INTO judgments VALUES (?,?,?,?,?,?,?,?,?)",
            [(session_id, s.idx, s.item_id, s.type, cid, pos, s.left_cand, choices[cid], dwell_ms)
             for pos, cid in enumerate(s.row_order)])
        done = s.idx + 1 >= self.n_screens(session_id)
        if done:
            self.db.execute("UPDATE sessions SET completed=1, finished_at=? WHERE session_id=?",
                            (minute_now(), session_id))
        self.db.execute("COMMIT")
        return done

    @_locked
    def rows(self, sql: str) -> list[dict]:
        cur = self.db.execute(sql)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    @_locked
    def backup(self, dest: Path) -> None:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        out = sqlite3.connect(str(dest))
        with out:
            self.db.backup(out)
        out.close()
