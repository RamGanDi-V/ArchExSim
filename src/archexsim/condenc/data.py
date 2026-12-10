"""Training data from v5 description runs. Pure Python (no torch) so it is testable anywhere.

A record of ``descriptions.jsonl`` (archsim_describe v5 runner) looks like::

    {"image_path": "News_360_4_1.jpg", "project": "News_360", "status": "ok",
     "model": "deepseek/deepseek-v4.1-flash",
     "description": {"categories": {"openings": {"L1": "...", "L2": "...", "L3": "..."}, ...},
                     "composition": {"L1": ..., "L2": ..., "L3": ...}}}

Every non-empty sentence becomes one target ``Sentence(image, category, level, teacher, text)``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

CATEGORIES = ["site_and_landscape", "spatial_and_form", "openings", "material_and_texture",
              "decorative_and_finish", "structural_and_supporting", "composition"]
LEVELS = ["L1", "L2", "L3"]

# Condition texts given to the encoder for a category. Several phrasings so the model does not
# key on one token string, and some aspect-style wording (position / size / count / shape /
# material), which is how the PoC and the court-case conditions are written.
CONDITION_TEXTS: dict[str, list[str]] = {
    "site_and_landscape": ["site and landscape", "how the building sits on its site",
                           "the surroundings, ground and landscaping around the building",
                           "position of the building relative to its site"],
    "spatial_and_form": ["spatial form and massing", "the overall shape of the building volumes",
                         "how the masses are arranged and stacked",
                         "size, proportion and shape of the building volume"],
    "openings": ["openings", "the windows and doors", "arrangement of openings on the facade",
                 "number, size and position of the windows"],
    "material_and_texture": ["material and texture", "the facade materials",
                             "surface finish and texture of the walls",
                             "what the exterior is made of"],
    "decorative_and_finish": ["decoration and finish", "decorative elements on the facade",
                              "ornament, trim and finishing details",
                              "shape and position of decorative details"],
    "structural_and_supporting": ["structure and supports", "the visible structural elements",
                                  "columns, frames and supporting members",
                                  "how the building is held up"],
    "composition": ["overall composition", "the facade as a whole",
                    "overall arrangement of the facade elements", "overall impression of the exterior"],
}
NO_CONDITION = ""  # condition dropout: the target is then the composition sentence


@dataclass(frozen=True)
class Sentence:
    image: str      # image file name (key into the image folder)
    category: str
    level: str
    teacher: str
    text: str


def _block(desc: dict, cat: str):
    if cat == "composition":
        return desc.get("composition")
    return (desc.get("categories") or {}).get(cat)


def sentences_of(rec: dict, teacher: str | None = None) -> list[Sentence]:
    if rec.get("status", "ok") != "ok":
        return []
    desc = rec.get("description") or {}
    name = Path(rec["image_path"]).name
    t = teacher or rec.get("model", "?")
    out = []
    for c in CATEGORIES:
        blk = _block(desc, c)
        for lv in LEVELS:
            s = blk.get(lv, "") if isinstance(blk, dict) else (blk if isinstance(blk, str) and lv == "L3" else "")
            if isinstance(s, str) and s.strip():
                out.append(Sentence(name, c, lv, t, s.strip()))
    return out


def load_runs(paths: Iterable[str | Path]) -> tuple[list[Sentence], dict[str, str]]:
    """All sentences from one or more descriptions.jsonl files, plus image -> project."""
    sents, project = [], {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                got = sentences_of(rec)
                if got:
                    sents += got
                    project.setdefault(got[0].image, rec.get("project") or got[0].image)
    return sents, project


def split_images(images: Iterable[str], project: dict[str, str], val_frac: float = 0.05,
                 near_dups: Iterable[tuple[str, str]] = (), seed: int = 0) -> tuple[set, set]:
    """Train/val split by group: a group = one project, merged with near-duplicate pairs, so the
    same photo (or the same project page) never sits on both sides. Deterministic for a seed."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    images = sorted(set(images))
    for im in images:
        union("img:" + im, "prj:" + project.get(im, im))
    for a, b in near_dups:
        if a in project or b in project:
            union("img:" + a, "img:" + b)
    groups = defaultdict(list)
    for im in images:
        groups[find("img:" + im)].append(im)

    def h(g):  # stable hash, independent of PYTHONHASHSEED
        return hashlib.sha1(f"{seed}:{g}".encode()).hexdigest()

    val, n_val = set(), int(round(val_frac * len(images)))
    for g in sorted(groups, key=h):
        if len(val) >= n_val:
            break
        val.update(groups[g])
    return set(images) - val, val


def index_by_image(sents: list[Sentence]) -> dict[str, dict[str, dict[str, list[int]]]]:
    """image -> teacher -> category -> [sentence indices]"""
    idx: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for i, s in enumerate(sents):
        idx[s.image][s.teacher][s.category].append(i)
    return idx


def sample_batch(images: list[str], idx, rng: random.Random, n_images: int, cats_per_image: int,
                 cond_dropout: float = 0.1, levels: tuple[str, ...] = tuple(LEVELS),
                 sents: list[Sentence] | None = None) -> list[tuple[str, str, int]]:
    """One training batch: (image, condition text, target sentence index) triples.

    Per image: one teacher, ``cats_per_image`` distinct categories (so the batch holds the same
    image under different conditions = cross-aspect negatives), one level per category.
    With probability ``cond_dropout`` a query gets no condition and the composition target."""
    out = []
    for im in rng.sample(images, min(n_images, len(images))):
        teacher = rng.choice(sorted(idx[im]))
        by_cat = idx[im][teacher]
        cats = [c for c in CATEGORIES if by_cat.get(c)]
        for c in rng.sample(cats, min(cats_per_image, len(cats))):
            cand = by_cat[c]
            if sents is not None:
                pref = [i for i in cand if sents[i].level in levels]
                cand = pref or cand
            cond = rng.choice(CONDITION_TEXTS[c])
            if c == "composition" and rng.random() < cond_dropout:
                cond = NO_CONDITION
            out.append((im, cond, rng.choice(cand)))
    return out
