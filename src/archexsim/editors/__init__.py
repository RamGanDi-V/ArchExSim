"""Editing backends. Add a new one by subclassing ``Editor`` and registering it."""

from __future__ import annotations

from typing import Callable

from .base import EditResult, Editor
from .flux2_klein import Flux2KleinEditor
from .identity import IdentityEditor
from .openrouter import OpenRouterEditor


def _openrouter_flux() -> Editor:
    import os

    return OpenRouterEditor(model=os.environ.get("ARCHEXSIM_OPENROUTER_FLUX_MODEL",
                                                 "black-forest-labs/flux.2-klein-4b"))


REGISTRY: dict[str, Callable[[], Editor]] = {
    "openrouter (Nano Banana, eval only)": OpenRouterEditor,
    "flux2-klein-4b (Colab GPU)": Flux2KleinEditor,
    "flux2-klein-4b (OpenRouter API, eval only)": _openrouter_flux,
    "identity (test)": IdentityEditor,
}

_cache: dict[str, Editor] = {}


def get_editor(name: str) -> Editor:
    if name not in _cache:
        _cache[name] = REGISTRY[name]()
    return _cache[name]


__all__ = ["EditResult", "Editor", "REGISTRY", "get_editor"]
