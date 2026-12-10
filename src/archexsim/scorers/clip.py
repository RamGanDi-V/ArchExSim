"""CLIP baseline (weights: openai/clip-vit-base-patch32, MIT).

``score`` = cosine similarity of image embeddings (ignores the condition).
With a condition, ``details`` also reports how strongly each image matches
the condition text and the gap between them, as a naive text-guided check.
"""

from __future__ import annotations

from ._torch import device, torch_available
from .base import ScoreResult, Scorer

DEFAULT = "openai/clip-vit-base-patch32"


def _embeds(out):
    # transformers < 5 returns a tensor; >= 5 returns an output object whose
    # pooler_output holds the projected embeddings.
    return out if hasattr(out, "norm") else out.pooler_output


class ClipScorer(Scorer):
    name = "clip"
    license_note = "CLIP weights MIT"

    def __init__(self, model_id: str = DEFAULT):
        self.model_id = model_id
        self._m = None

    def available(self):
        return torch_available()

    def _load(self):
        if self._m is None:
            from transformers import CLIPModel, CLIPProcessor

            self._m = (CLIPModel.from_pretrained(self.model_id).to(device()).eval(),
                       CLIPProcessor.from_pretrained(self.model_id))
        return self._m

    def score(self, a, b, condition=None):
        import torch

        model, proc = self._load()
        with torch.no_grad():
            px = proc(images=[a.convert("RGB"), b.convert("RGB")], return_tensors="pt").to(device())
            img = _embeds(model.get_image_features(**px))
            img = img / img.norm(dim=-1, keepdim=True)
            details = {"model": self.model_id}
            if condition:
                tx = proc(text=[condition], return_tensors="pt", padding=True, truncation=True).to(device())
                t = _embeds(model.get_text_features(**tx))
                t = t / t.norm(dim=-1, keepdim=True)
                ta, tb = (img @ t.T).squeeze(-1).tolist()
                details |= {"text_match_a": ta, "text_match_b": tb, "text_match_gap": abs(ta - tb)}
            s = float(img[0] @ img[1])
        return ScoreResult(self.name, s, uses_condition=False, details=details)
