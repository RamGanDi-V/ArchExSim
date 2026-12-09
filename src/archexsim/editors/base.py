"""Editor interface.

An editor takes an anchor image and an instruction (optionally a mask) and
returns an edited image plus the facts needed for the pair record. New
backends (another API, another open-weight model on Colab) only need to
implement ``edit`` and register themselves in ``archexsim.editors.REGISTRY``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class EditResult:
    image: Image.Image
    model_id: str
    model_version: str = ""
    seed: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # "eval_only" when the provider's terms forbid training models on outputs.
    usage_restriction: str = "none"
    raw: dict[str, Any] = field(default_factory=dict)  # provider metadata (no secrets)


class Editor(ABC):
    name: str = "base"
    #: Short note shown in the UI next to the editor choice.
    terms_note: str = ""

    def available(self) -> tuple[bool, str]:
        """(ok, reason). Lets the UI explain why an editor cannot run here."""
        return True, ""

    @abstractmethod
    def edit(
        self,
        image: Image.Image,
        instruction: str,
        mask: Image.Image | None = None,
        seed: int | None = None,
        **kwargs: Any,
    ) -> EditResult: ...
