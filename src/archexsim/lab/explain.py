"""Where do A and B look alike on this criterion? Heat maps over each image, three ways.

| mode        | what the map is                                                        | cost                  |
|-------------|------------------------------------------------------------------------|-----------------------|
| occlusion   | blur one grid cell of A (or B) and measure how much sim(A, B | c) drops | grid² + 1 passes per image; works for every method |
| attention   | DIOR only: attention of the last input token (the one whose state is   | one pass per image    |
|             | the embedding) over the image tokens, mean of heads and last layers    |                       |
| box         | the Qwen3-VL box the localize-then-compare baseline cropped            | one generation        |

Default (late layers, last token, contrast vs the neutral prompt) chosen by
``scripts/exp_highlight_pointing.py``: on 41 CC0 photos with OWLv2 door/window boxes it gave the
highest median lift (door 14.2, windows 3.8; centre prior 1.5 / 2.2); contrast mattered most.

Caveats shown in the UI: attention is not the score's cause (attention maps can disagree with
what the embedding depends on); occlusion is closer to the score but coarse and the blurred patch
is itself a change; features spread over the whole building (proportion, rhythm, mass relations)
should give broad maps, a small blob there is the suspicious case.

When the pair comes from the edit lab with a painted mask, ``mask_overlap`` reports how much of
the map's mass falls inside the edited region against the region's area (lift > 1 = the map points
at the edit). Every map is saved (``<lab dir>/heat/*.npy``) and logged in ``explain_runs.jsonl``.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime

import numpy as np
from PIL import Image, ImageFilter

from . import compare

MODES = {"attention": "LVLM attention (DIOR)", "occlusion": "가려 보기 (점수 변화)", "box": "박스 (먼저 짚고 비교)"}


# ---------------------------------------------------------------- occlusion
def _occluded(img: Image.Image, grid: int) -> list[tuple[tuple[int, int], Image.Image]]:
    w, h = img.size
    blurred = img.filter(ImageFilter.GaussianBlur(radius=max(w, h) / 25))
    out = []
    for r in range(grid):
        for c in range(grid):
            box = (c * w // grid, r * h // grid, (c + 1) * w // grid, (r + 1) * h // grid)
            x = img.copy()
            x.paste(blurred.crop(box), box)
            out.append(((r, c), x))
    return out


def occlusion(method, x: Image.Image, y: Image.Image, criterion: str, grid: int = 4,
              signed: bool = False) -> tuple[np.ndarray, float]:
    """Heat over x: drop of sim(x, y | criterion) when each cell of x is blurred. Positive = the cell
    supports the similarity (shared part); negative = blurring it makes x closer to y (a part that
    differs). Clipped at 0 unless ``signed``."""
    cid = compare.cond_id(criterion) if criterion else ""
    xid, yid = compare.image_id(x), compare.image_id(y)
    occ = [(rc, compare.image_id(im), im) for rc, im in _occluded(x.convert("RGB"), grid)]
    images = {xid: x.convert("RGB"), yid: y.convert("RGB")}
    images.update({i: im for _, i, im in occ})
    method.set_inputs(images, {cid: criterion, "": ""})
    use = cid if getattr(method, "uses_condition", False) else ""
    method.prepare({(i, use) for i in images})
    base = method.sim(xid, yid, use)
    heat = np.zeros((grid, grid), dtype=np.float32)
    for (r, c), i, _ in occ:
        heat[r, c] = base - method.sim(i, yid, use)
    return (heat if signed else np.clip(heat, 0, None)), float(base)


# ---------------------------------------------------------------- DIOR (LVLM) attention
NEUTRAL = "the whole building"
LAYERS = {"late": "뒤쪽 1/3 층", "mid": "가운데 1/3 층", "all": "모든 층"}
QUERIES = {"last": "마지막 토큰 (임베딩을 만드는 자리)", "text": "이미지 뒤 문장 토큰 평균"}


def dior_attention_raw(method, img: Image.Image, criterion: str) -> dict:
    """One forward pass of the DIOR prompt with eager attention. Returns per-layer attention
    (heads averaged) from the last token and from the mean of the text tokens after the image,
    to the image tokens, plus the merged-patch grid. Cached on the method per (image, criterion)."""
    cache = method.__dict__.setdefault("_attn_cache", {})
    key = (compare.image_id(img), criterion)
    if key in cache:
        return cache[key]
    import torch

    from ..poc.embedders import _shrink

    model, proc = method._load()
    prev = getattr(model.config, "_attn_implementation", None)
    model.set_attn_implementation("eager")
    try:
        inputs = proc(text=[method.chat_text(proc, criterion)], images=[_shrink(img, method.long_side)],
                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_attentions=True)
    finally:
        if prev and prev != "eager":
            model.set_attn_implementation(prev)
    ids = inputs["input_ids"][0]
    pos = (ids == model.config.image_token_id).nonzero().flatten()
    after = torch.arange(int(pos[-1]) + 1, len(ids), device=ids.device)
    t, h, w = (int(v) for v in inputs["image_grid_thw"][0])
    m = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
    last, text = [], []
    for a in out.attentions:           # [1, heads, q, k]
        a = a[0].float().mean(0)       # [q, k]
        last.append(a[-1, pos].cpu().numpy())
        text.append(a[after][:, pos].mean(0).cpu().numpy())
    raw = {"last": np.stack(last), "text": np.stack(text), "grid": (t, h // m, w // m)}
    cache[key] = raw
    return raw


def attention_map(raw: dict, layers: str = "late", query: str = "last", neutral: dict | None = None) -> np.ndarray:
    """Pick layers and query token; with ``neutral`` (same image, prompt about the whole building),
    keep only attention the criterion adds over it (both normalized to sum 1, difference clipped)."""
    def pick(r):
        a = r[query]
        n = a.shape[0]
        sl = {"late": slice(2 * n // 3, n), "mid": slice(n // 3, 2 * n // 3), "all": slice(0, n)}[layers]
        v = a[sl].mean(0)
        return v / max(float(v.sum()), 1e-12)
    v = pick(raw)
    if neutral is not None:
        v = np.clip(v - pick(neutral), 0, None)
    t, gh, gw = raw["grid"]
    return v.reshape(t, gh, gw).mean(0)


def dior_attention(method, img: Image.Image, criterion: str, layers: str = "late", query: str = "last",
                   contrast: bool = False) -> np.ndarray:
    raw = dior_attention_raw(method, img, criterion)
    neutral = dior_attention_raw(method, img, NEUTRAL) if contrast else None
    return attention_map(raw, layers, query, neutral)


# ---------------------------------------------------------------- box
def box_map(crop_method, img: Image.Image, criterion: str) -> tuple[np.ndarray, str]:
    from .methods import parse_box

    ans = crop_method._ask(img, criterion)
    b = parse_box(ans)
    heat = np.zeros((100, 100), dtype=np.float32)
    if b is None:
        heat[:] = 1.0
        return heat, "box 없음 → 전체"
    x1, y1, x2, y2 = b
    heat[int(y1 * 100):max(int(y2 * 100), int(y1 * 100) + 1), int(x1 * 100):max(int(x2 * 100), int(x1 * 100) + 1)] = 1.0
    return heat, f"box {tuple(round(v, 2) for v in b)}"


# ---------------------------------------------------------------- drawing and measuring
def upsample(heat: np.ndarray, size: tuple[int, int], smooth: bool = True) -> np.ndarray:
    im = Image.fromarray((heat.astype(np.float32)))
    im = im.resize(size, Image.BILINEAR if smooth else Image.NEAREST)
    return np.asarray(im, dtype=np.float32)


def normalize(heat: np.ndarray) -> np.ndarray:
    h = heat - heat.min()
    return h / h.max() if h.max() > 0 else h


def overlay(img: Image.Image, heat: np.ndarray, smooth: bool = True, alpha: float = 0.7) -> Image.Image:
    """Dim the photo and paint the map on top (dark red -> yellow), opacity growing with the value."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h = normalize(upsample(heat, img.size, smooth))[..., None]
    color = np.concatenate([np.clip(0.6 + 0.4 * h * 2, 0, 1), np.clip(h * 1.3 - 0.3, 0, 1), np.zeros_like(h)], -1)
    a = alpha * h ** 0.8
    out = rgb * 0.55 * (1 - a) + color * a
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def mask_overlap(heat: np.ndarray, mask: Image.Image) -> dict:
    """Share of the map's mass inside the mask, the mask's area, and their ratio (lift)."""
    m = np.asarray(mask.convert("L").resize((heat.shape[1] * 8, heat.shape[0] * 8)), dtype=np.float32) > 127
    h = upsample(heat, (heat.shape[1] * 8, heat.shape[0] * 8), smooth=False)
    total = float(h.sum())
    area = float(m.mean())
    share = float(h[m].sum() / total) if total > 0 else 0.0
    return {"share_in_mask": round(share, 3), "mask_area": round(area, 3),
            "lift": round(share / area, 2) if area > 0 else None}


def explain(lab: compare.Lab, a: Image.Image, b: Image.Image, criterion: str, method_key: str, mode: str,
            grid: int = 4, mask_b: Image.Image | None = None, sources: dict | None = None,
            layers: str = "late", query: str = "last", contrast: bool = False, occ_sign: str = "similar") -> dict:
    """Maps over A and B for one criterion. Returns the record (also appended to explain_runs.jsonl)
    with ``heat_a``/``heat_b`` arrays and the overlay images under ``overlay_a``/``overlay_b``."""
    t0 = time.time()
    info = ""
    base = None
    if mode == "occlusion":
        m = lab.method(method_key)
        ha, base = occlusion(m, a, b, criterion, grid, signed=True)
        hb, _ = occlusion(m, b, a, criterion, grid, signed=True)
        sgn = 1 if occ_sign == "similar" else -1
        ha, hb = np.clip(sgn * ha, 0, None), np.clip(sgn * hb, 0, None)
        info = "닮게 만드는 부분" if sgn == 1 else "다르게 만드는 부분"
    elif mode == "attention":
        if not method_key.startswith("dior"):
            raise ValueError("attention maps are for DIOR methods only")
        m = lab.method(method_key)
        ha = dior_attention(m, a, criterion, layers, query, contrast)
        hb = dior_attention(m, b, criterion, layers, query, contrast)
        info = f"층 {LAYERS[layers]} · 질의 {QUERIES[query]}" + (" · 중립 문장 대비" if contrast else "")
    elif mode == "box":
        m = lab.method("crop-dinov2")
        method_key = "crop-dinov2"
        (ha, ia), (hb, ib) = box_map(m, a, criterion), box_map(m, b, criterion)
        info = f"A: {ia} · B: {ib}"
    else:
        raise ValueError(f"unknown mode {mode!r}")
    smooth = mode != "box"
    rid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    hd = compare.lab_dir() / "heat"
    hd.mkdir(exist_ok=True)
    np.save(hd / f"{rid}_A.npy", ha)
    np.save(hd / f"{rid}_B.npy", hb)
    rec = {"run_id": rid, "created": compare.now(), "kind": "explain", "mode": mode, "method": method_key,
           "criterion": criterion, "grid": grid if mode == "occlusion" else None,
           "occlusion_sign": occ_sign if mode == "occlusion" else None,
           "attention": {"layers": layers, "query": query, "contrast": contrast} if mode == "attention" else None,
           "a": {"id": compare.store_image(a), **(sources or {}).get("A", {})},
           "b": {"id": compare.store_image(b), **(sources or {}).get("B", {})},
           "score": base, "info": info, "heat_files": [f"heat/{rid}_A.npy", f"heat/{rid}_B.npy"],
           "mask_overlap_b": mask_overlap(hb, mask_b) if mask_b is not None else None,
           "seconds": round(time.time() - t0, 2), "commit": compare.git_commit()}
    with open(compare.lab_dir() / "explain_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {**rec, "heat_a": ha, "heat_b": hb,
            "overlay_a": overlay(a, ha, smooth), "overlay_b": overlay(b, hb, smooth)}


CAVEAT = ("**읽는 법** · 밝은 곳 = 이 방법이 이 기준 문장으로 A와 B를 비교할 때 기대는 곳 (개념 시연 단계예요).\n"
          "- *가려 보기*: 그 칸을 흐리게 했을 때 점수가 얼마나 바뀌는지. '닮게 만드는 부분'은 흐리면 점수가 떨어지는 칸, '다르게 만드는 부분'은 흐리면 점수가 오르는 칸이에요. 점수의 실제 근거에 가장 가깝지만 칸 단위로 거칠고, "
          "흐림 자체도 변화라서 잡음이 섞여요.\n"
          "- *DIOR attention*: 모델이 문장을 읽은 뒤 어디를 '보는지'. 점수의 원인과 다를 수 있어요.\n"
          "- *박스*: 먼저 짚고 비교 기준선이 자른 영역.\n"
          "- 비례·리듬·매스 관계처럼 건물 전체에 퍼진 특징은 넓게 나오는 게 정상이에요. 그런 문장에서 작은 점 하나만 밝다면 오히려 의심해 볼 신호예요.")
