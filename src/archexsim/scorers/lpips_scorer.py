"""LPIPS (BSD-2). Perceptual distance, reported as similarity = 1 - distance.

Also used by QC: ``lpips_distance(a, b, outside_mask=mask)`` measures how much
the editor changed the region it was NOT asked to change.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..imageutils import binarize_mask
from ._torch import device
from .base import ScoreResult, Scorer

_NET = None


def _net():
    global _NET
    if _NET is None:
        import lpips

        _NET = lpips.LPIPS(net="alex", verbose=False).to(device()).eval()
    return _NET


def _tensor(img: Image.Image, size: int):
    import torch

    arr = np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC)).astype("float32")
    t = torch.from_numpy(arr).permute(2, 0, 1)[None] / 127.5 - 1.0
    return t.to(device())


def lpips_distance(a: Image.Image, b: Image.Image, outside_mask: Image.Image | None = None,
                   size: int = 512) -> float:
    """LPIPS distance; with ``outside_mask``, the masked (edited) area is greyed out in both."""
    import torch

    b = b.convert("RGB").resize(a.size, Image.LANCZOS)
    if outside_mask is not None:
        m = binarize_mask(outside_mask, a.size)
        if m is not None:
            grey = Image.new("RGB", a.size, (128, 128, 128))
            a = Image.composite(grey, a.convert("RGB"), m)
            b = Image.composite(grey, b, m)
    with torch.no_grad():
        return float(_net()(_tensor(a, size), _tensor(b, size)).item())


class LpipsScorer(Scorer):
    name = "lpips"
    license_note = "LPIPS BSD-2"

    def available(self):
        try:
            import lpips  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            return False, "Install extras: pip install -e '.[scorers]'"
        return True, ""

    def score(self, a, b, condition=None):
        d = lpips_distance(a, b)
        return ScoreResult(self.name, 1.0 - d, uses_condition=False, details={"distance": d})
