"""Small image helpers shared by editors, scorers and the app."""

from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
from PIL import Image


def to_rgb(img: Image.Image) -> Image.Image:
    return img if img.mode == "RGB" else img.convert("RGB")


def to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    to_rgb(img).save(buf, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def from_b64(data: str) -> Image.Image:
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data)))


def sha256_image(img: Image.Image) -> str:
    return hashlib.sha256(np.asarray(to_rgb(img)).tobytes()).hexdigest()


def binarize_mask(mask: Image.Image | None, size: tuple[int, int]) -> Image.Image | None:
    """Return an L-mode mask (255 = editable) resized to ``size``, or None if empty."""
    if mask is None:
        return None
    m = mask.convert("L").resize(size, Image.NEAREST)
    arr = (np.asarray(m) > 0).astype(np.uint8) * 255
    if arr.max() == 0:
        return None
    return Image.fromarray(arr, mode="L")


def composite_with_mask(
    original: Image.Image, edited: Image.Image, mask: Image.Image
) -> Image.Image:
    """Keep ``original`` outside the mask and ``edited`` inside it.

    Guarantees pixels outside the mask are unchanged, whatever the editor did.
    """
    original = to_rgb(original)
    edited = to_rgb(edited).resize(original.size, Image.LANCZOS)
    m = binarize_mask(mask, original.size)
    if m is None:
        return original.copy()
    return Image.composite(edited, original, m)


def mask_overlay(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Transparent RGBA overlay marking the mask in red (for editors that take markup)."""
    m = binarize_mask(mask, size)
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    if m is not None:
        red = Image.new("RGBA", size, (255, 0, 0, 140))
        overlay.paste(red, (0, 0), m)
    return overlay
