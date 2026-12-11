"""Training-free baselines for the PoC, behind one small interface.

A ``Method`` gives a similarity ``sim(a, b, cond)`` for image ids and a condition
id, after ``prepare`` has embedded what is needed. Embeddings are cached per
(image id, condition id) so every pair reuses them.

| method                 | weights (license)                         | condition used as        |
|------------------------|-------------------------------------------|--------------------------|
| clip, clip+textgap     | openai/clip-vit-large-patch14 (MIT)       | - / text-match gap       |
| siglip2, siglip2+textgap | google/siglip2-so400m-patch14-384 (Apache-2.0) | - / text-match gap |
| dinov2                 | facebook/dinov2-base (Apache-2.0)         | -                        |
| dior                   | Qwen/Qwen2.5-VL-7B-Instruct (Apache-2.0)  | prompt; last-token state |
| qwen3vlemb, qwen3vlemb-nocond | Qwen/Qwen3-VL-Embedding-2B (Apache-2.0) | instruction       |

DIOR (Kawarada et al., WACV 2026; official code MIT) is re-implemented here from
the paper's description: prompt ``Describe this image in one word regarding
{condition}: "``, chat template with generation prompt, hidden state of the last
input token. Differences from the official code: native 2D position ids (the
official batch-size-1 path overrides them), our conditions are sentences rather
than short noun phrases.

Qwen3-VL-Embedding's embedder class is loaded at run time from the model
snapshot (``scripts/qwen3_vl_embedding.py``, Apache-2.0); it is not vendored.
"""

from __future__ import annotations

import gc
import importlib.util
import sys
from abc import ABC, abstractmethod
from typing import Iterable

import numpy as np
from PIL import Image

ImgId = str
CondId = str


def _norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _batches(xs: list, n: int) -> Iterable[list]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _features(out, model, projection: str) -> np.ndarray:
    """``get_*_features`` returns a tensor in transformers 4.x and a ``BaseModelOutputWithPooling``
    in 5.x. Take the pooled output and, for CLIP-style models, make sure it is projected."""
    t = out if hasattr(out, "float") else out.pooler_output
    proj_dim = getattr(model.config, "projection_dim", None)
    proj = getattr(model, projection, None)
    if proj_dim and proj is not None and t.shape[-1] != proj_dim:
        t = proj(t)
    return t.float().cpu().numpy()


class Method(ABC):
    name: str = "base"
    uses_condition: bool = False

    def __init__(self):
        self.images: dict[ImgId, Image.Image] = {}
        self.conds: dict[CondId, str] = {}

    def set_inputs(self, images: dict[ImgId, Image.Image], conds: dict[CondId, str]) -> None:
        self.images, self.conds = images, conds

    @abstractmethod
    def prepare(self, needed: set[tuple[ImgId, CondId]]) -> None:
        """Compute embeddings for every (image, condition) that ``sim`` will be asked about."""

    @abstractmethod
    def sim(self, a: ImgId, b: ImgId, cond: CondId) -> float: ...

    def unload(self) -> None:
        """Free GPU memory before the next method loads."""
        for k in list(vars(self)):
            if k.startswith("_m"):
                setattr(self, k, None)
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------- image-only + text gap
class _ImageText(Method):
    """Shared body for CLIP and SigLIP 2 (image embedding + optional text embedding)."""

    model_id = ""
    text_kwargs: dict = {}

    def __init__(self, textgap: bool = False, model_id: str | None = None, batch: int = 16):
        super().__init__()
        self.textgap = textgap
        self.uses_condition = textgap
        self.model_id = model_id or self.model_id
        self.batch = batch
        self._m = None
        self.img: dict[ImgId, np.ndarray] = {}
        self.txt: dict[CondId, np.ndarray] = {}

    def _load(self):
        if self._m is None:
            from transformers import AutoModel, AutoProcessor

            self._m = (AutoModel.from_pretrained(self.model_id).to(_device()).eval(),
                       AutoProcessor.from_pretrained(self.model_id))
        return self._m

    def _image_feats(self, imgs: list[Image.Image]) -> np.ndarray:
        import torch

        model, proc = self._load()
        with torch.no_grad():
            px = proc(images=[i.convert("RGB") for i in imgs], return_tensors="pt").to(_device())
            return _features(model.get_image_features(**px), model, "visual_projection")

    def _text_feats(self, texts: list[str]) -> np.ndarray:
        import torch

        model, proc = self._load()
        with torch.no_grad():
            tx = proc(text=texts, return_tensors="pt", truncation=True, **self.text_kwargs)
            return _features(model.get_text_features(**tx.to(_device())), model, "text_projection")

    def prepare(self, needed):
        ids = sorted({i for i, _ in needed} - set(self.img))
        for chunk in _batches(ids, self.batch):
            for i, e in zip(chunk, _norm(self._image_feats([self.images[x] for x in chunk]))):
                self.img[i] = e
        if self.textgap:
            cids = sorted({c for _, c in needed if c} - set(self.txt))
            for chunk in _batches(cids, 64):
                for c, e in zip(chunk, _norm(self._text_feats([self.conds[x] for x in chunk]))):
                    self.txt[c] = e

    def sim(self, a, b, cond):
        if not self.textgap:
            return float(self.img[a] @ self.img[b])
        t = self.txt[cond]
        return 1.0 - abs(float(self.img[a] @ t) - float(self.img[b] @ t))


class Clip(_ImageText):
    model_id = "openai/clip-vit-large-patch14"
    text_kwargs = {"padding": True}

    @property
    def name(self):
        return "clip+textgap" if self.textgap else "clip"


class SigLIP2(_ImageText):
    model_id = "google/siglip2-so400m-patch14-384"
    # SigLIP 2 was trained with fixed-length (64) padded text.
    text_kwargs = {"padding": "max_length", "max_length": 64}

    @property
    def name(self):
        return "siglip2+textgap" if self.textgap else "siglip2"


class DinoV2(Method):
    name = "dinov2"
    model_id = "facebook/dinov2-base"

    def __init__(self, model_id: str | None = None, batch: int = 32):
        super().__init__()
        self.model_id = model_id or self.model_id
        self.batch = batch
        self._m = None
        self.img: dict[ImgId, np.ndarray] = {}

    def prepare(self, needed):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if self._m is None:
            self._m = (AutoModel.from_pretrained(self.model_id).to(_device()).eval(),
                       AutoImageProcessor.from_pretrained(self.model_id))
        model, proc = self._m
        ids = sorted({i for i, _ in needed} - set(self.img))
        for chunk in _batches(ids, self.batch):
            with torch.no_grad():
                px = proc(images=[self.images[x].convert("RGB") for x in chunk],
                          return_tensors="pt").to(_device())
                cls = model(**px).last_hidden_state[:, 0].float().cpu().numpy()
            for i, e in zip(chunk, _norm(cls)):
                self.img[i] = e

    def sim(self, a, b, cond):
        return float(self.img[a] @ self.img[b])


# ---------------------------------------------------------------- conditional (per image x condition)
class _PerCondition(Method):
    uses_condition = True

    def __init__(self):
        super().__init__()
        self.emb: dict[tuple[ImgId, CondId], np.ndarray] = {}

    @abstractmethod
    def _embed(self, imgs: list[Image.Image], texts: list[str]) -> np.ndarray: ...

    batch = 8

    def prepare(self, needed):
        todo = sorted(set(needed) - set(self.emb))
        for chunk in _batches(todo, self.batch):
            embs = _norm(self._embed([self.images[i] for i, _ in chunk],
                                     [self.conds.get(c, "") for _, c in chunk]))
            for key, e in zip(chunk, embs):
                self.emb[key] = e

    def sim(self, a, b, cond):
        return float(self.emb[(a, cond)] @ self.emb[(b, cond)])


def _shrink(img: Image.Image, long_side: int) -> Image.Image:
    img = img.convert("RGB")
    s = long_side / max(img.size)
    return img if s >= 1 else img.resize((round(img.width * s), round(img.height * s)),
                                         Image.BICUBIC)


class Dior(_PerCondition):
    name = "dior"
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    prompt = 'Describe this image in one word regarding {c}: "'

    def __init__(self, model_id: str | None = None, layer: int = -1, long_side: int = 700,
                 batch: int = 8, prompt: str | None = None, name: str = "dior"):
        super().__init__()
        self.model_id = model_id or self.model_id
        self.layer, self.long_side, self.batch = layer, long_side, batch
        self.prompt = prompt or self.prompt
        self.name = name
        self._m = None

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            proc = AutoProcessor.from_pretrained(self.model_id)
            proc.tokenizer.padding_side = "left"  # last position = last real token
            # Turing (RTX 20xx, T4) has no native bf16: use fp16 there
            bf16 = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8
            model = AutoModelForImageTextToText.from_pretrained(
                self.model_id, dtype=torch.bfloat16 if bf16 else torch.float16,
                device_map=_device()).eval()
            self._m = (model, proc)
        return self._m

    def chat_text(self, proc, condition: str) -> str:
        c = condition.strip().rstrip(".") or "the whole building"
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": self.prompt.format(c=c)}]}]
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _embed(self, imgs, texts):
        import torch

        model, proc = self._load()
        inputs = proc(text=[self.chat_text(proc, t) for t in texts],
                      images=[_shrink(i, self.long_side) for i in imgs],
                      return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        return out.hidden_states[self.layer][:, -1, :].float().cpu().numpy()


class DiorAttr(Dior):
    """DIOR with the criterion split into attribute questions: one one-word DIOR query per
    attribute (shape, size, number, position/arrangement, material/colour) of the feature named by
    the condition; the per-attribute last-token states are normalised and concatenated, so the
    similarity is the mean over attributes."""

    ATTRS = ("shape", "size", "number", "position and arrangement", "material and colour")
    attr_prompt = 'Describe this image in one word regarding the {a} of {c}: "'

    def chat_text(self, proc, condition: str) -> str:  # condition = "<attr>\x00<criterion>"
        a, c = condition.split("\x00", 1)
        c = c.strip().rstrip(".") or "the whole building"
        msgs = [{"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": self.attr_prompt.format(a=a, c=c)}]}]
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _embed(self, imgs, texts):
        parts = []
        for a in self.ATTRS:
            e = super()._embed(imgs, [f"{a}\x00{t}" for t in texts])
            parts.append(e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-8))
        return np.concatenate(parts, axis=1)


INSTRUCTION = ("Represent this building facade photo with respect to the following design "
               "feature, ignoring everything else: {c}")


def load_qwen3vl_embedder(model_id: str = "Qwen/Qwen3-VL-Embedding-2B"):
    """The official Qwen3VLEmbedder class, loaded at run time from the model snapshot
    (scripts/qwen3_vl_embedding.py) or the official GitHub repo (Apache-2.0); not vendored."""
    import os
    import subprocess

    import torch
    from huggingface_hub import snapshot_download

    path = snapshot_download(model_id)
    script = f"{path}/scripts/qwen3_vl_embedding.py"
    if not os.path.exists(script):
        repo = "/tmp/Qwen3-VL-Embedding"
        if not os.path.exists(repo):
            subprocess.run(["git", "clone", "--depth", "1",
                            "https://github.com/QwenLM/Qwen3-VL-Embedding", repo], check=True)
        script = f"{repo}/src/models/qwen3_vl_embedding.py"
    spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen3_vl_embedding"] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen3VLEmbedder(model_name_or_path=path, torch_dtype=torch.bfloat16)


class Qwen3VLEmb(_PerCondition):
    model_id = "Qwen/Qwen3-VL-Embedding-2B"

    def __init__(self, use_condition: bool = True, model_id: str | None = None, batch: int = 8,
                 long_side: int = 1024):
        super().__init__()
        self.use_condition = use_condition
        self.uses_condition = use_condition
        self.model_id = model_id or self.model_id
        self.batch, self.long_side = batch, long_side
        self._m = None

    @property
    def name(self):
        return "qwen3vlemb" if self.use_condition else "qwen3vlemb-nocond"

    def _load(self):
        if self._m is None:
            self._m = load_qwen3vl_embedder(self.model_id)
        return self._m

    def prepare(self, needed):
        if not self.use_condition:  # one embedding per image, reused for every condition
            needed = {(i, "") for i, _ in needed}
        super().prepare(needed)

    def sim(self, a, b, cond):
        c = cond if self.use_condition else ""
        return float(self.emb[(a, c)] @ self.emb[(b, c)])

    def _embed(self, imgs, texts):
        m = self._load()
        items = []
        for img, t in zip(imgs, texts):
            d = {"image": _shrink(img, self.long_side)}
            if self.use_condition and t:
                d["instruction"] = INSTRUCTION.format(c=t.strip())
            items.append(d)
        out = m.process(items)
        return out.float().cpu().numpy() if hasattr(out, "cpu") else np.asarray(out)


def _condenc() -> Method:
    """Trained conditional encoder (checkpoint from env ARCHEXSIM_CONDENC_CKPT)."""
    from ..condenc.poc_method import CondEnc

    return CondEnc()


def _teacher(mode: str, model: str | None = None) -> Method:
    """Describe-then-compare with a training-data teacher (default env ARCHEXSIM_TEACHER_MODEL;
    ``teacher-route@<openrouter id>`` picks another teacher)."""
    from ..condenc.teacher import TeacherRoute

    if mode == "ask":
        from ..condenc.teacher import TeacherAsk

        return TeacherAsk(model=model)
    return TeacherRoute(mode, model=model)


def build_methods(names: Iterable[str]) -> list[Method]:
    table = {
        "clip": lambda: Clip(), "clip+textgap": lambda: Clip(textgap=True),
        "siglip2": lambda: SigLIP2(), "siglip2+textgap": lambda: SigLIP2(textgap=True),
        "dinov2": lambda: DinoV2(), "dior": lambda: Dior(),
        # DIOR variants: answer as a short phrase instead of one word; a middle layer instead of
        # the last; the small Qwen3-VL-2B (the LVLM whose vision tower could be adapted cheaply)
        "dior-phrase": lambda: Dior(prompt='Describe this image in a short phrase regarding {c}: "',
                                    name="dior-phrase"),
        "dior-mid": lambda: Dior(layer=-8, name="dior-mid"),
        "dior-q3-2b": lambda: Dior(model_id="Qwen/Qwen3-VL-2B-Instruct", name="dior-q3-2b"),
        "dior-q3-2b-attr": lambda: DiorAttr(model_id="Qwen/Qwen3-VL-2B-Instruct", name="dior-q3-2b-attr"),
        "dior-attr": lambda: DiorAttr(name="dior-attr"),
        "dior-q3-2b-mid": lambda: Dior(model_id="Qwen/Qwen3-VL-2B-Instruct", layer=-8,
                                       name="dior-q3-2b-mid"),
        "qwen3vlemb": lambda: Qwen3VLEmb(), "qwen3vlemb-nocond": lambda: Qwen3VLEmb(False),
        "condenc": _condenc,
        "teacher-route": lambda: _teacher("route"), "teacher-blind": lambda: _teacher("blind"),
        "teacher-ask": lambda: _teacher("ask"),
    }
    out = []
    for n in names:
        if n.startswith(("teacher-route@", "teacher-blind@", "teacher-ask@")):
            mode, model = n[len("teacher-"):].split("@", 1)
            out.append(_teacher(mode, model))
            continue
        if n.startswith("dior-adapt:"):  # vision-tower LoRA adapter at a gain (archexsim.adapt)
            from ..adapt.dior_adapted import parse_name

            out.append(parse_name(n))
            continue
        if n not in table:
            raise KeyError(f"unknown method {n!r}; choose from {sorted(table)}")
        out.append(table[n]())
    return out


ALL_METHODS = ["clip", "clip+textgap", "siglip2", "siglip2+textgap", "dinov2", "dior",
               "qwen3vlemb", "qwen3vlemb-nocond"]
