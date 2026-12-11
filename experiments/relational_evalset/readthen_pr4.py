"""Read-then-compare methods for the lab: read, for each photo on its own, "does this building have
the feature in the criterion sentence?", then compare what was read, instead of comparing two
image embeddings directly.

| key               | reads the feature with                                         | weights (license)                  |
|-------------------|----------------------------------------------------------------|------------------------------------|
| read-yes-q3-2b    | Qwen3-VL-2B: yes/no logit of "Does this building have ... ?"   | Qwen3-VL-2B-Instruct (Apache-2.0)  |
| read-siglip2      | SigLIP2: criterion text vs a neutral "a photo of a building"   | google/siglip2-so400m (Apache-2.0) |

Score of a pair = min(p_A, p_B): how sure we are that BOTH buildings have the feature. It says
whether the two buildings share the pointed feature, not how alike their versions of it are.

Bias correction. Small VLMs answer "yes" to most questions (Qwen3-VL-2B said yes to 65% of
photos for upper-mass separation). The Qwen reader therefore subtracts the logit the same question
gets on a plain grey image (contextual calibration, Zhao et al. 2021). This only shifts the scale;
it does not change the order of photos, so the ranking quality is the model's own.

Measured on CC0 look-alike candidates (2026-12-11, Claude-only labels, AUC over 12-13 queries):
see /mnt/project-files/readcompare/README.md in the project files.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from archexsim.poc.embedders import Method, _device, _shrink

YES_PROMPT = "Does this building have the following feature: {c}? Answer yes or no."
NEUTRAL_TEXT = "a photo of a building"


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class _Reader(Method):
    """Shared part: one probability per (image, criterion); pair score = min of the two."""

    uses_condition = True

    def __init__(self):
        super().__init__()
        self.p: dict[tuple[str, str], float] = {}
        self.text: dict[tuple[str, str], str] = {}

    def _read(self, img: Image.Image, c: str) -> tuple[float, str]:  # -> (probability, evidence)
        raise NotImplementedError

    def prepare(self, needed):
        for i, cid in sorted(needed):
            c = self.conds.get(cid, "") or "the whole building"
            if (i, c) not in self.p:
                self.p[(i, c)], self.text[(i, c)] = self._read(self.images[i], c)

    def sim(self, a, b, cond):
        c = self.conds.get(cond, "") or "the whole building"
        return min(self.p[(a, c)], self.p[(b, c)])


class ReadYesQwen(_Reader):
    name = "read-yes-q3-2b"

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", logit=None):
        super().__init__()
        self.model_id = model_id
        self._logit = logit          # (image, question) -> yes-minus-no logit; for tests
        self._m = None
        self._grey: dict[str, float] = {}

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            if torch.cuda.is_available():
                dt = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            else:
                dt = torch.float32
            self._m = (AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dt,
                                                                   device_map=_device()).eval(),
                       AutoProcessor.from_pretrained(self.model_id))
        return self._m

    def _yes_no(self, img: Image.Image, q: str) -> float:
        if self._logit:
            return float(self._logit(img, q))
        import torch

        model, proc = self._load()
        tok = proc.tokenizer
        yes = [tok.convert_tokens_to_ids(t) for t in ("Yes", "yes")]
        no = [tok.convert_tokens_to_ids(t) for t in ("No", "no")]
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = proc(text=[text], images=[_shrink(img, 448)], return_tensors="pt").to(model.device)
        with torch.no_grad():
            lg = model(**x).logits[0, -1].float()
        return float(torch.logsumexp(lg[yes], 0) - torch.logsumexp(lg[no], 0))

    def _read(self, img, c):
        q = YES_PROMPT.format(c=c)
        if c not in self._grey:
            self._grey[c] = self._yes_no(Image.new("RGB", (448, 448), (128, 128, 128)), q)
        raw = self._yes_no(img, q)
        p = _sig(raw - self._grey[c])
        return p, f"특징 있음 확률 {p:.2f} (yes-no logit {raw:+.1f}, 회색 이미지 보정 {self._grey[c]:+.1f})"


class ReadSigLIP2(_Reader):
    name = "read-siglip2"

    def __init__(self, model_id: str = "google/siglip2-so400m-patch14-384", encode=None):
        super().__init__()
        self.model_id = model_id
        self._encode = encode        # (image, [texts]) -> (img_vec, text_vecs, scale); for tests
        self._m = None

    def _enc(self, img, texts):
        if self._encode:
            return self._encode(img, texts)
        import torch
        from transformers import AutoModel, AutoProcessor

        if self._m is None:
            self._m = (AutoModel.from_pretrained(self.model_id).to(_device()).eval(),
                       AutoProcessor.from_pretrained(self.model_id))
        m, p = self._m
        with torch.no_grad():
            iv = m.get_image_features(**p(images=[img.convert("RGB")], return_tensors="pt").to(m.device))
            tv = m.get_text_features(**p(text=texts, padding="max_length", max_length=64, truncation=True,
                                         return_tensors="pt").to(m.device))
        iv, tv = getattr(iv, "pooler_output", iv), getattr(tv, "pooler_output", tv)
        iv = torch.nn.functional.normalize(iv.float(), dim=-1)[0].cpu().numpy()
        tv = torch.nn.functional.normalize(tv.float(), dim=-1).cpu().numpy()
        return iv, tv, float(m.logit_scale.exp())

    def _read(self, img, c):
        iv, tv, scale = self._enc(img, [c, NEUTRAL_TEXT])
        gap = float(np.asarray(tv[0]) @ iv - np.asarray(tv[1]) @ iv)
        p = _sig(scale * gap)
        return p, f"특징 있음 확률 {p:.2f} (문장 − 중립 문장 코사인 {gap:+.3f})"
