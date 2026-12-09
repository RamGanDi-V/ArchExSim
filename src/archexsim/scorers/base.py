"""Scorer interface shared by the workbench and the public demo.

``score(a, b, condition)`` returns a similarity for images ``a`` (reference)
and ``b`` (compared image), optionally under a natural-language condition.
Baselines that ignore the condition say so with ``uses_condition=False``; the
demo shows them side by side with condition-aware methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class ScoreResult:
    scorer: str
    score: float  # higher = more similar
    uses_condition: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    heatmap: Image.Image | None = None

    def to_record(self) -> dict[str, Any]:
        return {"score": round(float(self.score), 6), "uses_condition": self.uses_condition,
                **self.details}


class Scorer(ABC):
    name: str = "base"
    license_note: str = ""

    def available(self) -> tuple[bool, str]:
        return True, ""

    @abstractmethod
    def score(self, a: Image.Image, b: Image.Image, condition: str | None = None) -> ScoreResult: ...
