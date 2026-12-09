"""Editing backends. Add a new one by subclassing ``Editor`` and registering it."""

from __future__ import annotations

from typing import Callable

from .base import EditResult, Editor
from .flux2_klein import Flux2KleinEditor
from .identity import IdentityEditor
from .openrouter import OpenRouterEditor

REGISTRY: dict[str, Callable[[], Editor]] = {
    "openrouter (Nano Banana, eval only)": OpenRouterEditor,
    "flux2-klein-4b (Colab GPU)": Flux2KleinEditor,
    "identity (test)": IdentityEditor,
}

_cache: dict[str, Editor] = {}


def get_editor(name: str) -> Editor:
    if name not in _cache:
        _cache[name] = REGISTRY[name]()
    return _cache[name]


__all__ = ["EditResult", "Editor", "REGISTRY", "get_editor"]
