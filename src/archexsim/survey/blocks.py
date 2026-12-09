"""Block files, validation and per-session randomization.

Block file (one per block, ``blocks_dir/<block_id>.json``)::

  {"block_id": "B3", "version": "v1",
   "items": [
     {"item_id": "T0412", "type": "main",
      "ref": "img/a_0137.webp", "cand": ["img/e_0137_window.webp", "img/e_0137_roof.webp"],
      "conditions": [
        {"cond_id": "C1", "text": "...", "aspect": "opening", "level": "L2", "role": "target", "expected": 1},
        {"cond_id": "C2", "text": "...", "aspect": "roof", "level": "L1", "role": "preserved", "expected": 0},
        {"cond_id": "C3", "text": "...", "aspect": "opening", "level": "L3", "role": "target", "expected": 1}]},
     {"item_id": "S01", "type": "sentinel", ...},           # one cand is the reference file itself
     {"item_id": "T0412", "type": "repeat"}]}               # copies T0412, sides swapped

``expected`` is the index (0/1) of the candidate that is correct by construction;
it is never sent to the browser. Practice screens (type "practice") come from
the optional practice file and are shown first; they are stored but excluded
from analysis.

Randomization per session (seed stored): order of main+sentinel screens,
left/right placement, order of the condition rows. Repeats are inserted at
least ``min_repeat_gap`` screens after their original, with sides swapped.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TYPES = {"main", "sentinel", "repeat", "practice"}


@dataclass
class Condition:
    cond_id: str
    text: str
    aspect: str = ""
    level: str = ""
    role: str = ""
    expected: int | None = None  # server only


@dataclass
class Item:
    item_id: str
    type: str
    ref: str
    cand: list[str]
    conditions: list[Condition]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Block:
    block_id: str
    version: str
    items: list[Item]  # main + sentinel + repeat (+ practice only in the practice file)


@dataclass
class Screen:
    idx: int            # presentation order (0-based, practice included)
    item_id: str
    type: str
    left_cand: int      # which candidate index is shown on the left (as "A")
    row_order: list[str]  # cond_ids in displayed order


class BlockError(ValueError):
    pass


def _parse_items(raw_items: list[dict], where: str) -> list[Item]:
    by_id: dict[str, Item] = {}
    out: list[Item] = []
    for n, d in enumerate(raw_items):
        t = d.get("type")
        if t not in TYPES:
            raise BlockError(f"{where} item {n}: bad type {t!r}")
        if t == "repeat" and "ref" not in d:
            if d["item_id"] not in by_id:
                raise BlockError(f"{where} repeat {d['item_id']} has no earlier original")
            it = copy.deepcopy(by_id[d["item_id"]])
            it.type = "repeat"
            out.append(it)
            continue
        conds = [Condition(**c) for c in d["conditions"]]
        it = Item(d["item_id"], t, d["ref"], list(d["cand"]), conds, d.get("meta", {}))
        if len(it.cand) != 2:
            raise BlockError(f"{where} {it.item_id}: cand must have 2 images")
        if len({c.cond_id for c in conds}) != len(conds) or not conds:
            raise BlockError(f"{where} {it.item_id}: cond_ids must be unique and non-empty")
        for c in conds:
            if c.expected not in (0, 1, None):
                raise BlockError(f"{where} {it.item_id}/{c.cond_id}: expected must be 0, 1 or null")
        if t == "sentinel":
            if it.ref not in it.cand:
                raise BlockError(f"{where} sentinel {it.item_id}: one cand must be the ref file")
            k = it.cand.index(it.ref)
            if any(c.expected != k for c in conds):
                raise BlockError(f"{where} sentinel {it.item_id}: expected must be {k} for all rows")
        if t in ("main", "sentinel"):
            if it.item_id in by_id:
                raise BlockError(f"{where}: duplicate item_id {it.item_id}")
            by_id[it.item_id] = it
        out.append(it)
    return out


def load_block(path: Path) -> Block:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    items = _parse_items(d["items"], Path(path).name)
    if any(i.type == "practice" for i in items):
        raise BlockError(f"{path}: practice items belong in the practice file")
    return Block(d["block_id"], d.get("version", ""), items)


def load_blocks(blocks_dir: Path) -> dict[str, Block]:
    blocks = {}
    for p in sorted(Path(blocks_dir).glob("*.json")):
        b = load_block(p)
        if b.block_id in blocks:
            raise BlockError(f"duplicate block_id {b.block_id}")
        blocks[b.block_id] = b
    if not blocks:
        raise BlockError(f"no block files in {blocks_dir}")
    return blocks


def load_practice(path: Path | None) -> list[Item]:
    if not path:
        return []
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    items = _parse_items(d["items"], Path(path).name)
    if any(i.type != "practice" for i in items):
        raise BlockError("practice file may only contain type 'practice'")
    return items


def plan_screens(block: Block, practice: list[Item], seed: int, min_gap: int = 15,
                 max_tries: int = 2000) -> list[Screen]:
    """Deterministic screen plan for one session."""
    rng = random.Random(seed)
    base = [i for i in block.items if i.type in ("main", "sentinel")]
    repeats = [i for i in block.items if i.type == "repeat"]
    n = len(base) + len(repeats)
    for _ in range(max_tries):
        order = base[:]
        rng.shuffle(order)
        seq: list[tuple[Item, str]] = [(i, i.type) for i in order]
        ok = True
        for r in rng.sample(repeats, len(repeats)):
            orig = next(k for k, (i, t) in enumerate(seq) if i.item_id == r.item_id and t != "repeat")
            lo = orig + min_gap + 1  # at least min_gap screens in between
            if lo > len(seq):
                ok = False
                break
            seq.insert(rng.randint(lo, len(seq)), (r, "repeat"))
        if ok and len(seq) == n:
            break
    else:
        raise BlockError(f"cannot place repeats {min_gap} screens apart in block {block.block_id}")

    screens: list[Screen] = []
    left_of: dict[str, int] = {}
    for it in practice:
        screens.append(Screen(len(screens), it.item_id, "practice", rng.randint(0, 1),
                              rng.sample([c.cond_id for c in it.conditions], len(it.conditions))))
    for it, t in seq:
        if t == "repeat":
            left = 1 - left_of[it.item_id]
        else:
            left = rng.randint(0, 1)
            left_of[it.item_id] = left
        rows = rng.sample([c.cond_id for c in it.conditions], len(it.conditions))
        screens.append(Screen(len(screens), it.item_id, t, left, rows))
    return screens


def item_lookup(block: Block, practice: list[Item]) -> dict[tuple[str, str], Item]:
    """(item_id, type) -> Item; repeats resolve to the same content as their original."""
    out = {(i.item_id, i.type): i for i in practice}
    for i in block.items:
        out[(i.item_id, i.type)] = i
    return out
