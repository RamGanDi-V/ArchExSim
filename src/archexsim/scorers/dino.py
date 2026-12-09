"""DINOv2 baseline (facebook/dinov2-base, Apache-2.0). Ignores the condition.

This is also the "no text" setting of SteerViT, used in the demo to show that
one global number cannot separate aspects.
"""

from __future__ import annotations

from ._torch import device, torch_available
from .base import ScoreResult, Scorer

DEFAULT = "facebook/dinov2-base"


class DinoScorer(Scorer):
    name = "dinov2"
    license_note = "DINOv2 Apache-2.0"

    def __init__(self, model_id: str = DEFAULT):
        self.model_id = model_id
        self._m = None

    def available(self):
        return torch_available()

    def _load(self):
        if self._m is None:
            from transformers import AutoImageProcessor, AutoModel

            self._m = (AutoModel.from_pretrained(self.model_id).to(device()).eval(),
                       AutoImageProcessor.from_pretrained(self.model_id))
        return self._m

    def score(self, a, b, condition=None):
        import torch

        model, proc = self._load()
        with torch.no_grad():
            px = proc(images=[a.convert("RGB"), b.convert("RGB")], return_tensors="pt").to(device())
            out = model(**px)
            cls = out.last_hidden_state[:, 0]
            cls = cls / cls.norm(dim=-1, keepdim=True)
            s = float(cls[0] @ cls[1])
        return ScoreResult(self.name, s, uses_condition=False, details={"model": self.model_id})
