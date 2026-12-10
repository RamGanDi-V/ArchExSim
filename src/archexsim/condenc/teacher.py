"""Ring 1 of the main-idea check: does the TEACHER (the MLLM descriptions the encoder learns
from) already see the aspect differences?

"Describe, then compare": each image is described with the SAME v5 prompt used for the
training data (6 categories + composition x L1-L3, one teacher model through OpenRouter), the
sentences are embedded with the same frozen text embedder as the training targets
(Qwen3-VL-Embedding-2B text side, MRL 1024), and

    teacher-route : sim(A, B | c) = mean_l cos(A[k, l], B[k, l]),  k = category whose sentences
                    of A are closest to the condition text c (automatic routing; no labels)
    teacher-blind : the same averaged over all categories (condition-blind control)

Both are ``Method``s, so the PoC order metrics and the what-if probe score them exactly like
the baselines. If teacher-route is not condition-selective, a student trained on these
sentences cannot be either: fix the descriptions before training the encoder.

Descriptions are cached per (image bytes, model, prompt version) in ARCHEXSIM_TEACHER_CACHE
(default <ARCHEXSIM_DATA_DIR>/teacher_cache). Outputs are text about eval images; the API key
comes only from OPENROUTER_API_KEY.
"""

from __future__ import annotations

import base64
import concurrent.futures as cf
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from ..poc.embedders import Method
from .data import CATEGORIES, LEVELS

PROMPT_VERSION = "v5-6cat-L123-2026-12-06"
DEFAULT_TEACHER = "deepseek/deepseek-v4.1-flash"
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# --- v5 prompt, verbatim from archsim_describe/v5_runner.py (the training-data prompt) -------
_CAT_DESC = [
    ("site_and_landscape",
     "Site and landscape: placement on the site, ground and terrain, orientation, and the visible "
     "relationship to surroundings (streets, neighbouring buildings, vegetation, water)."),
    ("spatial_and_form",
     "Spatial and form: massing and volumetric configuration, arrangement and hierarchy of volumes, "
     "articulation (setbacks, cantilevers, recesses), silhouette, proportions, and roof form."),
    ("openings",
     "Openings: windows, doors and other penetrations of the envelope; their shape, size, grouping, "
     "arrangement, rhythm, alignment and proportion of solid to void."),
    ("material_and_texture",
     "Material and texture: visible facade materials, surface finish, colour, texture, jointing, and "
     "how materials are distributed across the facade."),
    ("decorative_and_finish",
     "Decorative and finish elements: ornament, mouldings, cornices, railings, screens, louvres, "
     "patterns and other finishing or embellishing components."),
    ("structural_and_supporting",
     "Structural and supporting elements: visible columns, piers, beams, frames, load-bearing walls, "
     "cantilever supports and other exposed form-defining structure."),
]
SYSTEM_PROMPT = (
    "You are an architectural observer. You describe building exteriors precisely and neutrally, "
    "using only what is visible in the image. You never guess the identity, address, architect "
    "or owner of a building, and you never judge originality, quality, value, or legal protection."
)


def _user_prompt() -> str:
    cat_lines = "\n".join(f'- "{k}": {d}' for k, d in _CAT_DESC)
    lv = {"L1": "one sentence", "L2": "one sentence", "L3": "one sentence"}
    schema = {"categories": {k: lv for k, _ in _CAT_DESC}, "composition": lv}
    return (
        "Task: describe the MAIN building in the exterior photograph that follows this text.\n\n"
        "Aspect categories:\n" + cat_lines + "\n"
        '- "composition": how the most important visible elements are combined into the whole.\n\n'
        "For EACH category, pick the single most salient feature of that aspect and describe that SAME "
        "feature at three levels of abstraction:\n"
        "- L1 (relation): which parts are involved and how they relate or are organised. No counts, no "
        "dimensions, no specific shapes, materials or colours.\n"
        "- L2 (qualified relation): L1 plus qualitative form - shape, direction, proportion, rhythm, "
        "contrast. Still no counts or exact positions.\n"
        "- L3 (specific configuration): L2 plus the specific configuration you observe - counts, "
        "positions, sizes, and the form of individual elements.\n\n"
        "Rules:\n"
        "1. Describe only what you can confirm in the image. If a level cannot be confirmed, return \"\" "
        "for it; if the whole aspect cannot be confirmed, return \"\" for all three levels. A more "
        "detailed level may be empty when details are not visible, but never fill L3 while leaving L1 "
        "or L2 empty. Never guess or fill in typical features.\n"
        "2. Each non-empty level is exactly ONE sentence (no lists, no semicolon-chained clauses).\n"
        "3. Do not compare the building with others or judge how unusual it is.\n"
        "4. Do not name the building, its location, architect, or owner. Do not use style labels "
        "(e.g., 'brutalist', 'colonial'); describe the features.\n"
        "5. Do not evaluate originality, beauty, quality, or legal protectability.\n"
        "6. Write in English. Return ONLY one JSON object, no markdown, with exactly this structure:\n"
        + json.dumps(schema, indent=2)
    )


USER_PROMPT = _user_prompt()


def _jpeg(img: Image.Image, max_edge: int) -> bytes:
    im = img.convert("RGB")
    s = min(1.0, max_edge / max(im.size)) if max_edge > 0 else 1.0
    if s < 1.0:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def parse_description(text: str) -> dict[str, dict[str, str]]:
    """{category: {level: sentence}} from the model's JSON answer (empty strings kept)."""
    t = re.sub(r"<think>.*?</think>", "", (text or "").strip(), flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", t, flags=re.S)
    t = m.group(1) if m else t[t.find("{"): t.rfind("}") + 1]
    obj = json.loads(t)
    cats = obj.get("categories") or {}
    if "composition" not in obj and isinstance(cats.get("composition"), dict):
        obj["composition"] = cats.pop("composition")
    out = {}
    for c in CATEGORIES:
        blk = obj.get("composition") if c == "composition" else cats.get(c)
        blk = blk if isinstance(blk, dict) else {}
        out[c] = {lv: (blk.get(lv) or "").strip() if isinstance(blk.get(lv), str) else ""
                  for lv in LEVELS}
    return out


# Models whose reasoning cannot be switched off on OpenRouter (v5 runner ran them at "low").
REASONING_LOW = ("openai/", "google/gemini", "z-ai/", "anthropic/")


def _body(model: str, jpeg: bytes, json_mode: bool = True, reasoning: str | None = "auto",
          seed: bool = True) -> dict:
    body = {"model": model, "temperature": 0.0, "max_tokens": 2500,
            "provider": {"allow_fallbacks": True, "data_collection": "deny"},
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": [
                             {"type": "text", "text": USER_PROMPT},
                             {"type": "image_url", "image_url": {
                                 "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}]}]}
    if seed:
        body["seed"] = 0
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    if reasoning == "auto":
        reasoning = "low" if model.startswith(REASONING_LOW) else "none"
    if reasoning == "none":
        body["reasoning"] = {"enabled": False}
    elif reasoning:
        body["reasoning"] = {"effort": reasoning, "exclude": True}
    return body


def openrouter_describer(model: str, max_edge: int = 256, retries: int = 3):
    """describe(jpeg_bytes) -> raw answer text. max_edge 256 = the size the training images had.

    On HTTP 400 the request is retried with fewer options (no reasoning switch, no JSON mode,
    no seed), as some providers reject one of them; the error text of the last try is raised."""
    import requests

    variants = [dict(), dict(reasoning=None), dict(reasoning=None, json_mode=False, seed=False)]

    def describe(jpeg: bytes) -> str:
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        last = ""
        for v in variants:
            for i in range(retries):
                r = requests.post(CHAT_URL, json=_body(model, jpeg, **v), timeout=180,
                                  headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 200:
                    msg = r.json()["choices"][0]["message"].get("content") or ""
                    if msg.strip():
                        return msg
                    last = "empty answer"
                    continue
                last = f"HTTP {r.status_code}: {r.text[:400]}"
                if r.status_code == 400:
                    break  # try the next, simpler request
                if r.status_code in (401, 402, 403, 404):
                    raise RuntimeError(f"teacher {model}: {last}")
                time.sleep(2 * (i + 1))
        raise RuntimeError(f"teacher {model} failed: {last}")

    describe.max_edge = max_edge  # type: ignore[attr-defined]
    return describe


def qwen_text_embedder(dim: int = 1024):
    from .train import embed_texts

    holder = {}

    def embed(texts: list[str]) -> np.ndarray:
        from ..poc.embedders import load_qwen3vl_embedder

        if "m" not in holder:
            holder["m"] = load_qwen3vl_embedder()
        return embed_texts(texts, dim, 32, holder["m"]).astype(np.float32)

    embed.holder = holder  # type: ignore[attr-defined]
    return embed


class TeacherRoute(Method):
    """See module docstring. ``mode`` = "route" or "blind"."""

    def __init__(self, mode: str = "route", model: str | None = None, cache: str | None = None,
                 describe: Callable[[bytes], str] | None = None,
                 embed: Callable[[list[str]], np.ndarray] | None = None, max_edge: int = 256,
                 workers: int = 8):
        super().__init__()
        self.mode = mode
        self.uses_condition = mode == "route"
        self.model = model or os.environ.get("ARCHEXSIM_TEACHER_MODEL", DEFAULT_TEACHER)
        root = cache or os.environ.get("ARCHEXSIM_TEACHER_CACHE") or \
            str(Path(os.environ.get("ARCHEXSIM_DATA_DIR", ".")) / "teacher_cache")
        self.cache = Path(root)
        self.max_edge, self.workers = max_edge, workers
        self._describe = describe
        self._embed = embed
        self.desc: dict[str, dict[str, dict[str, str]]] = {}
        self.vec: dict[str, np.ndarray] = {}
        self.routes: dict[tuple[str, str], str] = {}

    @property
    def name(self):
        default = os.environ.get("ARCHEXSIM_TEACHER_MODEL", DEFAULT_TEACHER)
        return f"teacher-{self.mode}" + ("" if self.model == default else f"@{self.model}")

    # -- descriptions (cached) --
    def _cache_file(self, jpeg: bytes) -> Path:
        h = hashlib.sha1(jpeg + f"|{self.model}|{PROMPT_VERSION}".encode()).hexdigest()
        return self.cache / self.model.replace("/", "__") / f"{h}.json"

    def _describe_one(self, img_id: str) -> tuple[str, dict]:
        jpeg = _jpeg(self.images[img_id], self.max_edge)
        f = self._cache_file(jpeg)
        if f.exists():
            return img_id, json.loads(f.read_text(encoding="utf-8"))["description"]
        if self._describe is None:
            self._describe = openrouter_describer(self.model, self.max_edge)
        raw = self._describe(jpeg)
        try:
            d = parse_description(raw)
        except Exception:  # noqa: BLE001  one retry on unparseable output
            raw = self._describe(jpeg)
            d = parse_description(raw)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"model": self.model, "prompt_version": PROMPT_VERSION,
                                 "max_edge": self.max_edge, "image_id": img_id,
                                 "usage_restriction": "eval_only", "description": d},
                                ensure_ascii=False), encoding="utf-8")
        return img_id, d

    def prepare(self, needed):
        ids = sorted({i for i, _ in needed} - set(self.desc))
        with cf.ThreadPoolExecutor(self.workers) as ex:
            for img_id, d in ex.map(self._describe_one, ids):
                self.desc[img_id] = d
        texts = {s for i in {i for i, _ in needed} for c in self.desc[i].values() for s in c.values() if s}
        if self.mode == "route":
            texts |= {self.conds.get(c, "") for _, c in needed if self.conds.get(c, "")}
        todo = sorted(texts - set(self.vec))
        if todo:
            if self._embed is None:
                self._embed = qwen_text_embedder()
            for t, v in zip(todo, self._embed(todo)):
                self.vec[t] = v / max(1e-8, float(np.linalg.norm(v)))

    def _cat_sim(self, a: str, b: str, c: str) -> float | None:
        vals = [float(self.vec[sa] @ self.vec[sb]) for lv in LEVELS
                if (sa := self.desc[a][c][lv]) and (sb := self.desc[b][c][lv])]
        return float(np.mean(vals)) if vals else None

    def route(self, a: str, cond: str) -> str:
        key = (a, cond)
        if key not in self.routes:
            t = self.conds.get(cond, "")
            best, best_s = "composition", -2.0
            if t in self.vec:
                for c in CATEGORIES:
                    for lv in LEVELS:
                        s = self.desc[a][c][lv]
                        if s and float(self.vec[t] @ self.vec[s]) > best_s:
                            best, best_s = c, float(self.vec[t] @ self.vec[s])
            self.routes[key] = best
        return self.routes[key]

    def sim(self, a, b, cond):
        if self.mode == "blind":
            vals = [v for c in CATEGORIES if (v := self._cat_sim(a, b, c)) is not None]
            return float(np.mean(vals)) if vals else 0.0
        c = self.route(a, cond)
        v = self._cat_sim(a, b, c)
        if v is None:
            v = self._cat_sim(a, b, "composition")
        return 0.0 if v is None else v

    def unload(self):
        if self.routes:
            out = self.cache / "routes.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a", encoding="utf-8") as f:
                for (a, cond), c in self.routes.items():
                    f.write(json.dumps({"method": self.name, "a": a, "cond": cond,
                                        "condition": self.conds.get(cond, ""), "category": c},
                                       ensure_ascii=False) + "\n")
        holder = getattr(self._embed, "holder", None)
        if holder:
            holder.clear()
        super().unload()


# ------------------------------------------------------------------ condition-specific teacher
ASK_VERSION = "ask-v1-2026-12-10"
ASK_PROMPT = (
    "Look at the building in the image and describe ONLY this feature: \"{condition}\".\n"
    "Write one or two neutral sentences about what is visible for exactly that feature in THIS "
    "image: which element it is, and its shape, size, count, position, arrangement and material "
    "as far as they apply. Be concrete and specific. If the feature is not visible, answer "
    "\"not visible\". No judgement of quality, style or originality. Answer with the sentences only."
)


class TeacherAsk(Method):
    """teacher-ask: sim(A, B | c) = cos(e(D(A, c)), e(D(B, c))), where D(x, c) is the teacher's
    description of image x restricted to the feature named by the condition text c (one call per
    image x condition, cached). An element+attribute-level teacher: if it is selective where
    teacher-route ties (two attributes of one category), descriptions must go below the category."""

    uses_condition = True

    def __init__(self, model: str | None = None, cache: str | None = None, max_edge: int = 512,
                 workers: int = 8, describe: Callable[[bytes, str], str] | None = None,
                 embed: Callable[[list[str]], np.ndarray] | None = None):
        super().__init__()
        self.model = model or os.environ.get("ARCHEXSIM_TEACHER_MODEL", DEFAULT_TEACHER)
        root = cache or os.environ.get("ARCHEXSIM_TEACHER_CACHE") or \
            str(Path(os.environ.get("ARCHEXSIM_DATA_DIR", ".")) / "teacher_cache")
        self.cache, self.max_edge, self.workers = Path(root), max_edge, workers
        self._describe, self._embed = describe, embed
        self.text: dict[tuple[str, str], str] = {}
        self.vec: dict[str, np.ndarray] = {}

    @property
    def name(self):
        default = os.environ.get("ARCHEXSIM_TEACHER_MODEL", DEFAULT_TEACHER)
        return "teacher-ask" + ("" if self.model == default else f"@{self.model}")

    def _ask(self, jpeg: bytes, condition: str) -> str:
        import requests

        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        body = {"model": self.model, "temperature": 0.0, "max_tokens": 300, "seed": 0,
                "provider": {"allow_fallbacks": True, "data_collection": "deny"},
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": [
                                 {"type": "text", "text": ASK_PROMPT.format(condition=condition)},
                                 {"type": "image_url", "image_url": {
                                     "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}]}]}
        if not self.model.startswith(REASONING_LOW):
            body["reasoning"] = {"enabled": False}
        last = ""
        for i in range(4):
            r = requests.post(CHAT_URL, json=body, timeout=120, headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 200:
                msg = (r.json()["choices"][0]["message"].get("content") or "").strip()
                msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.S).strip()
                if msg:
                    return msg
                last = "empty answer"
            else:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code == 400 and "reasoning" in body:
                    body.pop("reasoning")
                    continue
                if r.status_code in (401, 402, 403):
                    break
            time.sleep(2 * (i + 1))
        raise RuntimeError(f"teacher-ask {self.model}: {last}")

    def _one(self, item: tuple[str, str]) -> tuple[tuple[str, str], str]:
        img_id, cond_text = item
        jpeg = _jpeg(self.images[img_id], self.max_edge)
        h = hashlib.sha1(jpeg + f"|{self.model}|{ASK_VERSION}|{cond_text}".encode()).hexdigest()
        f = self.cache / ("ask__" + self.model.replace("/", "__")) / f"{h}.json"
        if f.exists():
            return item, json.loads(f.read_text(encoding="utf-8"))["text"]
        try:
            t = (self._describe or self._ask)(jpeg, cond_text)
        except Exception as e:  # noqa: BLE001  a failed call scores as "not visible", logged
            print(f"[teacher-ask] {img_id}: {e}")
            return item, "not visible"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"model": self.model, "version": ASK_VERSION, "image_id": img_id,
                                 "condition": cond_text, "usage_restriction": "eval_only", "text": t},
                                ensure_ascii=False), encoding="utf-8")
        return item, t

    def prepare(self, needed):
        todo = sorted({(i, self.conds.get(c, "")) for i, c in needed} - set(self.text))
        with cf.ThreadPoolExecutor(self.workers) as ex:
            for k, t in ex.map(self._one, todo):
                self.text[k] = t
        new = sorted(set(self.text.values()) - set(self.vec))
        if new:
            if self._embed is None:
                self._embed = qwen_text_embedder()
            for t, v in zip(new, self._embed(new)):
                self.vec[t] = v / max(1e-8, float(np.linalg.norm(v)))

    def sim(self, a, b, cond):
        t = self.conds.get(cond, "")
        return float(self.vec[self.text[(a, t)]] @ self.vec[self.text[(b, t)]])

    def unload(self):
        holder = getattr(self._embed, "holder", None)
        if holder:
            holder.clear()
        super().unload()
