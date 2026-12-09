"""Similarity scorers. Add a new one by subclassing ``Scorer`` and registering it."""

from __future__ import annotations

from typing import Callable

from .base import ScoreResult, Scorer
from .clip import ClipScorer
from .dino import DinoScorer
from .lpips_scorer import LpipsScorer
from .tpips import TpipsScorer

REGISTRY: dict[str, Callable[[], Scorer]] = {
    "clip": ClipScorer,
    "dinov2": DinoScorer,
    "lpips": LpipsScorer,
    "tpips (optional)": TpipsScorer,
}

_cache: dict[str, Scorer] = {}


def get_scorer(name: str) -> Scorer:
    if name not in _cache:
        _cache[name] = REGISTRY[name]()
    return _cache[name]


__all__ = ["REGISTRY", "ScoreResult", "Scorer", "get_scorer"]
