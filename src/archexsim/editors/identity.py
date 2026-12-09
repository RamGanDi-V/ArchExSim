"""Identity editor: returns the anchor unchanged. For tests and pipeline checks."""

from __future__ import annotations

from PIL import Image

from .base import EditResult, Editor


class IdentityEditor(Editor):
    name = "identity"
    terms_note = "No model. Returns the input image; use to test the pipeline."

    def edit(self, image: Image.Image, instruction: str, mask=None, seed=None, **kwargs) -> EditResult:
        return EditResult(image=image.convert("RGB").copy(), model_id="identity", seed=seed)
