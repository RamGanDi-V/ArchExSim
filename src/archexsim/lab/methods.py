"""Extra baselines for the lab, next to the PoC methods in ``archexsim.poc.embedders``.

| key                | what                                                          | weights (license)             |
|--------------------|---------------------------------------------------------------|-------------------------------|
| sscd               | copy-detection descriptor (no condition)                      | facebookresearch SSCD (MIT), torchscript from HF m3/sscd-copy-detection |
| crop-dinov2        | localize-then-compare: Qwen3-VL-2B grounds the criterion to a | Qwen3-VL-2B-Instruct (Apache-2.0) + DINOv2-base (Apache-2.0) |
|                    | box in each image, crop, DINOv2 cosine of the crops           |                               |

To add a method to the lab: write a ``archexsim.poc.embedders.Method`` subclass (``prepare`` +
``sim``), then register it with ``register(key, label, runs_on, uses_condition, factory)``.
If the method keeps text evidence per (image id, criterion) in a ``text`` dict, the lab shows it.
"""

from __future__ import annotations

import json
import re

import numpy as np
from PIL import Image

from ..poc.embedders import DinoV2, Method, _device, _norm, _shrink


class SSCD(Method):
    name = "sscd"
    model_id = "m3/sscd-copy-detection:sscd_disc_mixup.torchscript.pt"
    uses_condition = False

    def __init__(self):
        super().__init__()
        self._m = None
        self.emb: dict[str, np.ndarray] = {}

    def _load(self):
        if self._m is None:
            import torch
            from huggingface_hub import hf_hub_download

            repo, fname = self.model_id.split(":")
            self._m = torch.jit.load(hf_hub_download(repo, fname), map_location=_device()).eval()
        return self._m

    def prepare(self, needed):
        import torch
        import torchvision.transforms as T

        todo = sorted({i for i, _ in needed} - set(self.emb))
        if not todo:
            return
        m = self._load()
        tf = T.Compose([T.Resize((320, 320)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        with torch.no_grad():
            x = torch.stack([tf(self.images[i].convert("RGB")) for i in todo]).to(_device())
            e = _norm(m(x).float().cpu().numpy())
        self.emb.update(zip(todo, e))

    def sim(self, a, b, cond):
        return float(self.emb[a] @ self.emb[b])


GROUND_PROMPT = ('Locate the part of this building facade that the following description is about: "{c}". '
                 'Answer only with JSON: {{"bbox_2d": [x1, y1, x2, y2]}} in 0-1000 relative coordinates. '
                 'If it is the whole building, give the whole building.')


def parse_box(text: str) -> tuple[float, float, float, float] | None:
    """First four numbers after "bbox_2d" (or the first four numbers), as 0-1 fractions."""
    m = re.search(r"bbox_2d\D*([\d.]+)\D+([\d.]+)\D+([\d.]+)\D+([\d.]+)", text) or \
        re.search(r"([\d.]+)\D+([\d.]+)\D+([\d.]+)\D+([\d.]+)", text)
    if not m:
        return None
    x1, y1, x2, y2 = (float(v) / 1000.0 for v in m.groups())
    x1, x2 = sorted((min(max(x1, 0), 1), min(max(x2, 0), 1)))
    y1, y2 = sorted((min(max(y1, 0), 1), min(max(y2, 0), 1)))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        return None
    return x1, y1, x2, y2


def crop(img: Image.Image, box) -> Image.Image:
    if box is None:
        return img
    w, h = img.size
    x1, y1, x2, y2 = box
    return img.crop((int(x1 * w), int(y1 * h), max(int(x2 * w), int(x1 * w) + 1), max(int(y2 * h), int(y1 * h) + 1)))


class CropDino(Method):
    """Localize-then-compare baseline: ground the criterion to a box per image with Qwen3-VL-2B,
    crop, compare crops with DINOv2. No box found -> the whole image (logged in the evidence)."""

    name = "crop-dinov2"
    model_id = "Qwen/Qwen3-VL-2B-Instruct + facebook/dinov2-base"
    uses_condition = True

    def __init__(self, grounder: str = "Qwen/Qwen3-VL-2B-Instruct", locate=None, dino: Method | None = None):
        super().__init__()
        self.grounder = grounder
        self._locate = locate          # (image, criterion) -> raw answer text; for tests
        self._m = None
        self.dino = dino or DinoV2()
        self.text: dict[tuple[str, str], str] = {}
        self.boxes: dict[tuple[str, str], tuple | None] = {}

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            bf16 = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8
            self._m = (AutoModelForImageTextToText.from_pretrained(
                self.grounder, dtype=torch.bfloat16 if bf16 else torch.float16, device_map=_device()).eval(),
                AutoProcessor.from_pretrained(self.grounder))
        return self._m

    def _ask(self, img: Image.Image, c: str) -> str:
        if self._locate:
            return self._locate(img, c)
        import torch

        model, proc = self._load()
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": GROUND_PROMPT.format(c=c)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[_shrink(img, 896)], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def prepare(self, needed):
        crops = {}
        for i, cid in sorted(needed):
            c = self.conds.get(cid, "")
            key = (i, c)
            if key not in self.boxes:
                ans = self._ask(self.images[i], c) if c else ""
                self.boxes[key] = parse_box(ans) if c else None
                b = self.boxes[key]
                short = " ".join(ans.replace("```json", "").replace("```", "").split())[:120]
                self.text[key] = f"box {tuple(round(v, 2) for v in b)}" if b else \
                    "box 없음 → 전체 이미지" + (f" · 답: {short}" if short else "")
            crops[f"{i}|{cid}"] = crop(self.images[i], self.boxes[key])
        self.dino.set_inputs(crops, {"": ""})
        self.dino.prepare({(k, "") for k in crops})

    def sim(self, a, b, cond):
        return self.dino.sim(f"{a}|{cond}", f"{b}|{cond}", "")

    def unload(self):
        self.dino.unload()
        super().unload()


SCORE_PROMPT = ("Image 1 and Image 2 show building facades. Considering only this aspect: \"{c}\", "
                "how similar are the two buildings? Answer with one digit from 1 (completely different) "
                "to 7 (the same).")


class MllmScore(Method):
    """MLLM asked directly for a 1-7 similarity on the criterion; score = expected digit under the
    next-token distribution over "1".."7", mapped to 0-1, averaged over both image orders."""

    name = "mllm-score-q3-2b"
    uses_condition = True

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", ask=None):
        super().__init__()
        self.model_id = model_id
        self._ask = ask              # (img1, img2, criterion) -> probs over 1..7; for tests
        self._m = None
        self.cache: dict[tuple[str, str, str], float] = {}
        self.text: dict[tuple[str, str], str] = {}

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            bf16 = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8
            self._m = (AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=torch.bfloat16 if bf16 else torch.float16, device_map=_device()).eval(),
                AutoProcessor.from_pretrained(self.model_id))
        return self._m

    def _probs(self, i1: Image.Image, i2: Image.Image, c: str) -> np.ndarray:
        if self._ask:
            return np.asarray(self._ask(i1, i2, c), dtype=float)
        import torch

        model, proc = self._load()
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Image 1:"}, {"type": "image"},
                                             {"type": "text", "text": "Image 2:"}, {"type": "image"},
                                             {"type": "text", "text": SCORE_PROMPT.format(c=c)}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=[text], images=[_shrink(i1, 700), _shrink(i2, 700)], return_tensors="pt").to(model.device)
        ids = [proc.tokenizer.convert_tokens_to_ids(str(d)) for d in range(1, 8)]
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, ids].float()
        return torch.softmax(logits, -1).cpu().numpy()

    def prepare(self, needed):
        pass  # pairwise: computed in sim, cached per (a, b, criterion)

    def sim(self, a, b, cond):
        c = self.conds.get(cond, "") or "the whole building"
        key = (min(a, b), max(a, b), c)
        if key not in self.cache:
            digits = np.arange(1, 8)
            e1 = float(self._probs(self.images[a], self.images[b], c) @ digits)
            e2 = float(self._probs(self.images[b], self.images[a], c) @ digits)
            self.cache[key] = ((e1 + e2) / 2 - 1) / 6
            self.text[(b, c)] = f"기댓값 A→B {e1:.2f}, B→A {e2:.2f} (1-7)"
        return self.cache[key]
