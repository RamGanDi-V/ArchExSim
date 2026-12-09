"""Export judgments with server-only fields, and per-session quality flags (spec §4.1)."""

from __future__ import annotations

import csv
import io
from collections import defaultdict

from .blocks import Block, Item, item_lookup
from .store import SurveyStore

FAST_MS = 3000          # a screen under 3 s counts as fast
FAST_SCREENS_FLAG = 10  # >= 10 fast screens -> exclusion candidate


def judgment_rows(store: SurveyStore, blocks: dict[str, Block], practice: list[Item]) -> list[dict]:
    sessions = {s["session_id"]: s for s in store.rows("SELECT * FROM sessions")}
    lookups = {b: item_lookup(blk, practice) for b, blk in blocks.items()}
    out = []
    for j in store.rows("SELECT * FROM judgments ORDER BY session_id, screen_idx, row_pos"):
        s = sessions[j["session_id"]]
        it = lookups.get(s["block_id"], {}).get((j["item_id"], j["type"]))
        c = next((c for c in it.conditions if c.cond_id == j["cond_id"]), None) if it else None
        exp = c.expected if c else None
        out.append({
            **j, "block_id": s["block_id"], "block_version": s["block_version"],
            "role": s["role"], "experience": s["experience"], "completed": s["completed"],
            "text": c.text if c else "", "aspect": c.aspect if c else "", "level": c.level if c else "",
            "cond_role": c.role if c else "", "expected": exp,
            "correct": "" if exp is None or j["choice"] == "cant_tell" else int(j["choice"] == str(exp)),
        })
    return out


def session_flags(rows: list[dict], store: SurveyStore) -> list[dict]:
    by_s: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_s[r["session_id"]].append(r)
    out = []
    for s in store.rows("SELECT * FROM sessions ORDER BY started_at"):
        rs = by_s.get(s["session_id"], [])
        sent = [r for r in rs if r["type"] == "sentinel"]
        sentinel_failed = len({r["screen_idx"] for r in sent if r["choice"] != str(r["expected"])})
        dwell = {r["screen_idx"]: r["dwell_ms"] for r in rs if r["type"] != "practice"}
        fast = sum(1 for d in dwell.values() if d is not None and d < FAST_MS)
        # repeat consistency: same choice (as candidate index) for the same (item, cond)
        orig = {(r["item_id"], r["cond_id"]): r["choice"] for r in rs if r["type"] == "main"}
        rep = [(orig.get((r["item_id"], r["cond_id"])), r["choice"]) for r in rs if r["type"] == "repeat"]
        rep = [(a, b) for a, b in rep if a is not None]
        out.append({
            **s,
            "n_screens_answered": len(dwell),
            "sentinel_screens_failed": sentinel_failed,
            "exclude_sentinel": int(sentinel_failed > 0),
            "fast_screens": fast,
            "flag_fast": int(fast >= FAST_SCREENS_FLAG),
            "repeat_agreement": round(sum(a == b for a, b in rep) / len(rep), 3) if rep else "",
        })
    return out


def to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue()
