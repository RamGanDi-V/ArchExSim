"""Training examples for vision-tower adaptation, from the v5 description runs.

One example = (image file, prompt, target sentence). Two arms share the SAME images, categories,
levels and target sentences (same seed), and differ only in the prompt:

- ``crit``:    the prompt names the category as a criterion ("Describe the windows and doors of
               this building in one sentence."), so the model must use the criterion to produce
               the right sentence.
- ``generic``: the prompt names no criterion ("Describe this building in one sentence."). Same
               supervision tokens, so the arm measures what "seeing more facades with the teacher's
               vocabulary" alone does (domain exposure), without the criterion link.

Pure Python so it is testable without torch.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from ..condenc.data import CATEGORIES, CONDITION_TEXTS, Sentence, index_by_image

ARMS = ("crit", "generic")
CRIT_PROMPT = "Describe {c} of this building in one sentence."
GENERIC_PROMPT = "Describe this building in one sentence."


@dataclass(frozen=True)
class Example:
    image: str
    category: str
    level: str
    prompt: str
    target: str


def _crit_phrase(text: str) -> str:
    t = text.strip().rstrip(".")
    return t if t.lower().startswith(("the ", "how ", "what ", "number", "size", "position",
                                      "surface", "ornament", "columns", "overall", "arrangement",
                                      "shape")) else "the " + t


def prompt_for(arm: str, category: str, rng: random.Random) -> str:
    if arm == "generic":
        return GENERIC_PROMPT
    if arm != "crit":
        raise ValueError(f"unknown arm {arm!r}; choose from {ARMS}")
    return CRIT_PROMPT.format(c=_crit_phrase(rng.choice(CONDITION_TEXTS[category])))


def make_examples(sents: list[Sentence], images: list[str], arm: str, n_images: int,
                  cats_per_image: int = 2, levels: tuple[str, ...] = ("L1", "L2"),
                  categories: tuple[str, ...] = tuple(c for c in CATEGORIES if c != "composition"),
                  seed: int = 0) -> list[Example]:
    """Deterministic for (images, seed): the sampled (image, category, sentence) triples do not
    depend on ``arm``; only the prompt does (the prompt phrasing uses its own RNG)."""
    rng, prng = random.Random(seed), random.Random(seed + 1)
    idx = index_by_image(sents)
    pool = sorted(i for i in images if i in idx)
    out = []
    for im in rng.sample(pool, min(n_images, len(pool))):
        teacher = rng.choice(sorted(idx[im]))
        by_cat = idx[im][teacher]
        cats = [c for c in categories if any(sents[j].level in levels for j in by_cat.get(c, []))]
        for c in rng.sample(cats, min(cats_per_image, len(cats))):
            j = rng.choice([j for j in by_cat[c] if sents[j].level in levels])
            s = sents[j]
            out.append(Example(im, c, s.level, prompt_for(arm, c, prng), s.text))
    rng.shuffle(out)
    return out
