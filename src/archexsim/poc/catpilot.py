"""Category pilot: are the six v5 observation categories usable as comparison conditions?

One entry point for the whole pilot (synthetic anchors -> edits -> QC -> scores -> report):

    python -m archexsim.poc.catpilot all --data-dir <DIR> --out <RUN_DIR>
    python -m archexsim.poc.catpilot anchors|draft|edit|qc|score ...   (single steps)

Design (per anchor, 13 edits):
- For each of the six v5 categories, TWO edits that change two different attributes of that
  category (slot ``a`` and ``b``, e.g. openings: arrangement vs shape). Aspect keys are
  ``<category>:a`` and ``<category>:b``.
- One null edit (same editor, "change nothing") as the drift baseline.
Each spec carries L0-L3 condition sentences about the ORIGINAL feature in the anchor.

Questions the report answers, per method and condition level:
1. across-category: when category k is edited, does the condition on k react more than the
   conditions on the other categories? (selectivity, off-target ratio, target rank)
2. within-category: does the condition on attribute a react more to the edit of a than to the
   edit of b in the SAME category? (the limit of category-level descriptions)
3. null: is s(A, A0 | c) above s(A, B_k | c_k)?
Delta = s(A, A0 | c) - s(A, B | c) (drop of similarity against the editor's own null edit).

Anchors are generated with FLUX.2 [klein] 4B (Apache-2.0), so they and their edits can be used for
training. Specs and QC judges run through OpenRouter (text about the images, eval only). Specs
are not reviewed by a person in this pilot (``reviewed_by="auto-pilot"``); the report says so.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..anchors import Anchor, AnchorStore
from ..aspects import ASPECTS, KEEP_REST, Aspect
from ..imageutils import to_data_url
from ..pairs import PairStore
from ..pipeline import make_pair
from . import LEVELS
from .build import EDITOR_ALIASES, ItemStore, PocItem, poc_paths, qc_verdict, stable_seed
from .spec import CHAT_URL, LEVEL_RULES, EditSpec, SpecStore, null_spec

# v5 observation categories (same wording as the training-data prompt, condenc.teacher)
CATEGORIES: dict[str, str] = {
    "site_and_landscape": "placement on the site, ground and terrain, orientation, and the visible "
                          "relationship to surroundings (streets, neighbouring buildings, vegetation, water)",
    "spatial_and_form": "massing and volumetric configuration, arrangement and hierarchy of volumes, "
                        "articulation (setbacks, cantilevers, recesses), silhouette, proportions, roof form",
    "openings": "windows, doors and other penetrations of the envelope; their shape, size, grouping, "
                "arrangement, rhythm, alignment and proportion of solid to void",
    "material_and_texture": "visible facade materials, surface finish, colour, texture, jointing, and "
                            "how materials are distributed across the facade",
    "decorative_and_finish": "ornament, mouldings, cornices, railings, screens, louvres, patterns and "
                             "other finishing or embellishing components",
    "structural_and_supporting": "visible columns, piers, beams, frames, load-bearing walls, cantilever "
                                 "supports and other exposed form-defining structure",
}
SLOTS = ("a", "b")
CAT_ASPECTS = tuple(f"{c}:{s}" for c in CATEGORIES for s in SLOTS)
for _c, _d in CATEGORIES.items():  # register so pipeline / QC / specs accept the keys
    for _s in SLOTS:
        ASPECTS.setdefault(f"{_c}:{_s}", Aspect(f"{_c}:{_s}", f"{_c} ({_s})", _d, "{instruction}" + KEEP_REST))

SPEC_MODEL = "google/gemini-4-neon"  # same spec model as the what-if probe
JUDGES = "openai/gpt-6-luna,qwen/qwen3-vl-235b-a22b-instruct"  # two families, as in the PoC

ANCHOR_PROMPTS = [
    "a three-storey brick townhouse with tall arched windows, a stone cornice and a small front garden",
    "a modern two-storey concrete house with a cantilevered upper volume, horizontal ribbon windows and a lawn",
    "a five-storey office building with an exposed concrete column grid, recessed glazing and a plaza in front",
    "a timber-clad mountain house with a steep gable roof, a wooden balcony with railings, on a sloping site",
    "a white stucco Mediterranean villa with small square windows, blue shutters and a terracotta tile roof",
    "a corner apartment block with a stepped setback top, punched rectangular windows and metal balconies",
    "a small brick church-like hall with buttresses, a rose window and a pitched slate roof beside a street",
    "a glass and steel pavilion with exposed steel frames, a flat overhanging roof, standing by a pond",
]
ANCHOR_STYLE = (" Photorealistic architectural photograph, the whole building visible, frontal view of the "
                "main facade, eye level, overcast daylight, no people, no text, no logos.")

SPEC_PROMPT = """You prepare a controlled-edit test for a building facade image.
For EACH category below propose TWO edits, "a" and "b". Each edit changes ONE attribute of ONE
clearly visible feature of that category, and the two edits of a category change DIFFERENT
attributes (for example, openings: a = arrangement of the windows, b = shape of the windows).
An edit must stay inside its category, be clearly visible at full-image scale and be physically
plausible. If a category has nothing visible to edit, set feasible false and say why.

Categories:
{categories}

For each edit also write four condition sentences that describe the ORIGINAL feature and
attribute in this image that the edit will change (not the edited result):
{levels}
Use neutral, observable vocabulary. Do not judge originality, value, style quality or legal
protection. Do not use the words "expression" or "protected". English only.

Answer only with JSON:
{{"facade_viewpoint": "frontal|oblique|other",
  "specs": [{{"category": "<category key>", "slot": "a|b", "target": "<feature>",
             "attribute": "<attribute that changes>",
             "instruction": "<edit instruction, imperative, one sentence>",
             "conditions": {{"L0": "...", "L1": "...", "L2": "...", "L3": "..."}},
             "feasible": true/false, "why_not": ""}}, ...]}}"""

QC_VOCAB = list(CATEGORIES) + ["lighting", "viewpoint"]
QC_PROMPT = """You are checking a controlled edit of a building facade image.
Image 1 is the original. Image 2 is the edited version.
Requested change (category {aspect}): "{instruction}"

Answer only with JSON:
{{"requested_change_done": true/false,
  "other_changes": ["short description", ...],
  "other_changes_severity": 0-3,
  "changed_aspects": [{vocab}],
  "image_quality_ok": true/false,
  "comment": "one sentence"}}
For a null edit, requested_change_done means "the image is unchanged".
changed_aspects lists every category that differs between the images, including the requested
one (empty list if nothing changed)."""


def _chat(model: str, content: list, title: str, timeout: int = 180) -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (Colab Secrets).")
    r = requests.post(CHAT_URL, headers={"Authorization": f"Bearer {key}", "X-Title": title},
                      json={"model": model, "messages": [{"role": "user", "content": content}],
                            "temperature": 0}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"] or ""


def _json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON: {text[:200]!r}")
    return json.loads(m.group(0))


# ------------------------------------------------------------------ 1. anchors
def _gpu_gb() -> float:
    try:
        import torch

        return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0
    except ImportError:
        return 0.0


def _anchor_openrouter(prompt: str, seed: int, model: str):
    """Text-to-image through the OpenRouter Image API (no input image)."""
    from ..imageutils import from_b64

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (Colab Secrets).")
    r = requests.post("https://openrouter.ai/api/v1/images",
                      headers={"Authorization": f"Bearer {key}", "X-Title": "ArchExSim category pilot"},
                      json={"model": model, "prompt": prompt, "n": 1, "seed": seed, "aspect_ratio": "4:3",
                            "output_format": "png", "response_format": "b64_json"}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")
    item = r.json()["data"][0]
    img = from_b64(item["b64_json"]) if "b64_json" in item else \
        __import__("PIL.Image", fromlist=["Image"]).open(requests.get(item["url"], stream=True, timeout=300).raw)
    return img.convert("RGB")


def cmd_anchors(data_dir: Path, n: int, seed: int = 0, long_side: int = 1024, backend: str = "auto") -> None:
    """Generate n synthetic facades with FLUX.2 klein 4B (text to image) as anchors.

    backend: local (diffusers on a >=20 GB GPU), openrouter (same model through the API), or auto.
    """
    store = AnchorStore(data_dir)
    have = {a.id for a in store.list()}
    todo = [(i, p) for i, p in enumerate(ANCHOR_PROMPTS[:n]) if f"syn{i:02d}" not in have]
    if not todo:
        return
    if backend == "auto":
        backend = "local" if _gpu_gb() >= 20 else "openrouter"
    or_model = os.environ.get("ARCHEXSIM_OPENROUTER_FLUX_MODEL", "black-forest-labs/flux.2-klein-4b")
    pipe = ed = None
    if backend == "local":
        from ..editors.flux2_klein import Flux2KleinEditor

        ed = Flux2KleinEditor()
        ok, why = ed.available()
        if not ok:
            raise RuntimeError(why)
        pipe = ed._load()
    for i, p in todo:
        aid, prompt = f"syn{i:02d}", "A " + p + "." + ANCHOR_STYLE
        if backend == "local":
            import torch

            g = torch.Generator(device="cuda").manual_seed(seed + i)
            img = pipe(prompt=prompt, height=long_side * 3 // 4 // 16 * 16, width=long_side,
                       guidance_scale=ed.guidance, num_inference_steps=ed.steps, generator=g).images[0]
            author, lic = f"{ed.model_id} seed={seed + i}", "own"
        else:
            try:
                img = _anchor_openrouter(prompt, seed + i, or_model)
            except Exception as e:
                print(f"[anchors] {aid}: {e}")
                continue
            author, lic = f"{or_model} via OpenRouter seed={seed + i}", "own (eval_only: API output)"
        store.add(img, Anchor(id=aid, path="", source_url="generated", license=lic, author=author, title=p))
        print(f"[anchors] {aid} ({backend}): {p}")


# ------------------------------------------------------------------ 2. specs
def draft_one(img, anchor_id: str, model: str) -> list[EditSpec]:
    cats = "\n".join(f"- {k}: {d}" for k, d in CATEGORIES.items())
    lv = "\n".join(f"- {k}: {v}" for k, v in LEVEL_RULES.items())
    content = [{"type": "text", "text": SPEC_PROMPT.format(categories=cats, levels=lv)},
               {"type": "image_url", "image_url": {"url": to_data_url(img, "JPEG")}}]
    d = _json(_chat(model, content, "ArchExSim category pilot specs"))
    out = []
    for s in d.get("specs", []):
        key = f"{s.get('category')}:{s.get('slot')}"
        if key not in CAT_ASPECTS:
            continue
        out.append(EditSpec(
            anchor_id=anchor_id, aspect=key,
            target=f"{s.get('target', '')} / {s.get('attribute', '')}",
            instruction=s.get("instruction", ""),
            conditions={l: s.get("conditions", {}).get(l, "") for l in LEVELS},
            feasible=bool(s.get("feasible", True)), why_not=s.get("why_not", ""),
            viewpoint=d.get("facade_viewpoint", ""), drafted_by=model,
            reviewed_by="auto-pilot"))
    return out


def cmd_draft(data_dir: Path, model: str) -> None:
    astore = AnchorStore(data_dir)
    store = SpecStore(poc_paths(data_dir)[0])
    have = {s.anchor_id for s in store.all().values()}
    for a in astore.list():
        if a.id in have:
            continue
        try:
            specs = draft_one(astore.load_image(a), a.id, model)
        except Exception as e:
            print(f"[draft] {a.id}: {e}")
            continue
        store.append(specs)
        missing = sorted(set(CAT_ASPECTS) - {s.aspect for s in specs})
        print(f"[draft] {a.id}: {len(specs)} specs" + (f", missing {missing}" if missing else ""))


# ------------------------------------------------------------------ 3. edits
def cmd_edit(data_dir: Path, editors: list[str], retry_failed_of: str = "") -> None:
    """retry_failed_of=<editor>: only redo the edits that failed QC with that editor (plus a null
    edit per anchor as the new editor's own baseline)."""
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    specs_path, items_path = poc_paths(data_dir)
    specs = SpecStore(specs_path).all()
    items = ItemStore(items_path)
    done = {(i.anchor_id, i.aspect, i.editor) for i in items.all()}
    failed = None
    if retry_failed_of:
        recs = {r.pair_id: r for r in pstore.all()}
        failed = {(i.anchor_id, i.aspect) for i in items.all() if i.editor == retry_failed_of
                  and i.aspect != "null" and qc_verdict(recs[i.pair_id].qc, i.aspect) == "fail"}
    for a in astore.list():
        todo = [null_spec(a.id)] + [specs[f"{a.id}__{k}"] for k in CAT_ASPECTS
                                    if f"{a.id}__{k}" in specs and specs[f"{a.id}__{k}"].feasible]
        if failed is not None:
            todo = [t for t in todo if t.aspect == "null" or (a.id, t.aspect) in failed]
            if len(todo) == 1:
                continue
        img = astore.load_image(a)
        for ed in editors:
            for s in todo:
                if (a.id, s.aspect, ed) in done:
                    continue
                seed = stable_seed(a.id, s.aspect, ed)
                try:
                    rec, _ = make_pair(pstore, a, img, EDITOR_ALIASES[ed], s.aspect,
                                       s.full_instruction(), seed=seed,
                                       notes=f"catpilot spec={s.spec_id}")
                except Exception as e:
                    print(f"[edit] {a.id}/{s.aspect}/{ed}: {e}")
                    continue
                items.append(PocItem(a.id, s.aspect, ed, rec.pair_id, seed, s.spec_id))
                print(f"[edit] {a.id}/{s.aspect}/{ed} -> {rec.pair_id}")


# ------------------------------------------------------------------ 4. QC
def judge(model: str, anchor, edited, aspect: str, instruction: str) -> dict:
    content = [{"type": "text", "text": QC_PROMPT.format(
                   aspect=aspect, instruction=instruction,
                   vocab="|".join(f'"{v}"' for v in QC_VOCAB))},
               {"type": "image_url", "image_url": {"url": to_data_url(anchor, "JPEG")}},
               {"type": "image_url", "image_url": {"url": to_data_url(edited, "JPEG")}}]
    try:
        return _json(_chat(model, content, "ArchExSim category pilot QC", timeout=120))
    except Exception as e:
        return {"error": str(e)[:300]}


def cmd_qc(data_dir: Path, judges: list[str], redo: bool = False) -> None:
    from ..scorers.lpips_scorer import lpips_distance

    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    recs = {r.pair_id: r for r in pstore.all()}
    for it in ItemStore(poc_paths(data_dir)[1]).all():
        rec = recs[it.pair_id]
        if rec.qc and not redo:
            continue
        anchor, edited = astore.load_image(astore.get(it.anchor_id)), pstore.load(rec.edited_path)
        qc = {"lpips_full": lpips_distance(anchor, edited),
              "judges": {m: judge(m, anchor, edited, it.aspect, rec.instruction) for m in judges}}
        pstore.update(it.pair_id, qc=qc)
        print(f"[qc] {it.anchor_id}/{it.aspect}/{it.editor}: {qc_verdict(qc, it.aspect)}")


def category_verdict(qc: dict, aspect: str, max_severity: int = 1) -> str:
    """Category-level accept rule for this pilot: every judge lists the edit's CATEGORY among the
    changed aspects (the exact requested attribute change need not be perfect), image quality is
    ok, and changes in other categories are at most minor. Null edits: as in qc_verdict."""
    if aspect == "null":
        return qc_verdict(qc, aspect, max_severity)
    js = [j for j in (qc.get("judges") or {}).values() if isinstance(j, dict) and "error" not in j]
    if not js:
        return "unchecked"
    cat = aspect.split(":")[0]
    for j in js:
        ch = set(j.get("changed_aspects") or [])
        if not j.get("image_quality_ok", True) or cat not in ch:
            return "fail"
        if ch - {cat, "lighting", "viewpoint"} and int(j.get("other_changes_severity", 0) or 0) > max_severity:
            return "fail"
    return "pass"


# ------------------------------------------------------------------ 5. scores + metrics
def plan_all_conditions(specs, items, levels):
    """Like run.plan, but the conditions of an anchor come from ALL its feasible category specs,
    not only from the edits that passed QC: an edit must be compared against every category."""
    conds, rows, by = {}, [], {}
    for it in items:
        by.setdefault((it.anchor_id, it.editor), {})[it.aspect] = it.pair_id
    for (anchor, editor), edits in by.items():
        if "null" not in edits:
            continue
        ks = [k for k in CAT_ASPECTS if f"{anchor}__{k}" in specs and specs[f"{anchor}__{k}"].feasible]
        for lv in levels:
            for k in ks:
                cid = f"{anchor}|{k}|{lv}"
                conds[cid] = specs[f"{anchor}__{k}"].conditions[lv]
                for other, pid in edits.items():
                    rows.append(dict(editor=editor, level=lv, anchor_id=anchor, cond_aspect=k,
                                     other=other, a=f"A:{anchor}", b=pid, cond=cid))
    return conds, pd.DataFrame(rows)


NUISANCES = ("bright+", "bright-", "contrast-", "desaturate", "hue", "crop", "jpeg", "blur", "rotate")


def nuisance(img, kind: str):
    """Deterministic non-design change (case 1: the score should NOT move much)."""
    from PIL import ImageEnhance, ImageFilter

    im = img.convert("RGB")
    w, h = im.size
    if kind == "bright+":
        return ImageEnhance.Brightness(im).enhance(1.2)
    if kind == "bright-":
        return ImageEnhance.Brightness(im).enhance(0.8)
    if kind == "contrast-":
        return ImageEnhance.Contrast(im).enhance(0.75)
    if kind == "desaturate":
        return ImageEnhance.Color(im).enhance(0.5)
    if kind == "hue":
        hsv = np.array(im.convert("HSV")).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + 10) % 256
        from PIL import Image as _I

        return _I.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    if kind == "crop":
        d = int(0.06 * min(w, h))
        return im.crop((d, d, w - d, h - d)).resize((w, h))
    if kind == "jpeg":
        import io

        b = io.BytesIO()
        im.save(b, "JPEG", quality=30)
        from PIL import Image as _I

        return _I.open(io.BytesIO(b.getvalue())).convert("RGB")
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(1.5))
    if kind == "rotate":
        r = im.rotate(2.0, resample=3, expand=False)
        d = int(0.04 * min(w, h))
        return r.crop((d, d, w - d, h - d)).resize((w, h))
    raise KeyError(kind)


def invariance_rows(specs, items, images, conds, levels):
    """Add nuisance images of every anchor and score rows (A vs N_j | c) for all its conditions."""
    rows = []
    anchors = sorted({i.anchor_id for i in items})
    for an in anchors:
        a = f"A:{an}"
        for kind in NUISANCES:
            images[f"N:{an}:{kind}"] = nuisance(images[a], kind)
        for cid in [c for c in conds if c.startswith(an + "|") and c.split("|")[2] in levels]:
            for kind in NUISANCES:
                rows.append(dict(editor="nuisance", level=cid.split("|")[2], anchor_id=an,
                                 cond_aspect=cid.split("|")[1], other=f"nuis:{kind}", a=a,
                                 b=f"N:{an}:{kind}", cond=cid))
    return pd.DataFrame(rows)


def invariance_metrics(scores: pd.DataFrame) -> pd.DataFrame:
    """Per method x level: target drop T = 1 - s(A, B_k | c_k) of each (QC-passed) edit vs the
    nuisance drops N = 1 - s(A, N_j | c_k) of the same anchor and condition.
    auc = P(T > N) (1 = every design edit moves its criterion more than every nuisance; 0.5 =
    nuisance moves it as much); nuisance_ratio = median N / median T (lower is better)."""
    out = []
    s = scores.assign(dr=1 - scores.score)
    for (m, lv), g in s.groupby(["method", "level"]):
        nz = g[g.editor == "nuisance"]
        tg = g[(g.editor != "nuisance") & (g.other == g.cond_aspect)]
        if tg.empty or nz.empty:
            continue
        nmap = nz.groupby(["anchor_id", "cond_aspect"]).dr.apply(np.array).to_dict()
        wins = []
        for r in tg.itertuples():
            n = nmap.get((r.anchor_id, r.cond_aspect))
            if n is not None:
                wins.append(float(((r.dr > n) + 0.5 * (r.dr == n)).mean()))
        out.append(dict(method=m, level=lv, n_target=len(tg), auc=float(np.mean(wins)),
                        median_target_drop=float(tg.dr.median()),
                        median_nuisance_drop=float(nz.dr.median()),
                        nuisance_ratio=float(nz.dr.median() / max(tg.dr.median(), 1e-9)),
                        worst_nuisance=nz.groupby("other").dr.median().idxmax()))
    return pd.DataFrame(out)


def deltas(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, editor, level, anchor, condition j, edit k): delta = s(A,A0|c_j) - s(A,B_k|c_j)."""
    keys = ["method", "editor", "level", "anchor_id", "cond_aspect"]
    null = scores[scores.other == "null"].set_index(keys).score.rename("s_null")
    d = scores[scores.other != "null"].join(null, on=keys)
    d["delta"] = d.s_null - d.score
    d = d.dropna(subset=["delta"])  # no null edit for that anchor/editor: no baseline
    return d.rename(columns={"other": "edit"})


def edit_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """Per (method, editor, level, anchor, edited aspect k)."""
    out = []
    for (m, ed, lv, an, k), g in d.groupby(["method", "editor", "level", "anchor_id", "edit"]):
        by = dict(zip(g.cond_aspect, g.delta))
        if k not in by:
            continue
        cat = k.split(":")[0]
        sib = f"{cat}:{'b' if k.endswith(':a') else 'a'}"
        others = [v for j, v in by.items() if j.split(":")[0] != cat]
        tgt = by[k]
        row = dict(method=m, editor=ed, level=lv, anchor_id=an, edit=k, category=cat,
                   target_delta=tgt, others_median=float(np.median(others)) if others else np.nan,
                   off_target_ratio=(float(np.mean(np.abs(others))) / abs(tgt)) if others and abs(tgt) > 1e-9 else np.nan)
        row["selectivity"] = tgt - row["others_median"] if others else np.nan
        r = pd.Series(by).rank(ascending=False, method="average")
        row["target_rank"], row["n_conds"] = float(r[k]), len(by)
        if sib in by:  # same category, other attribute's condition
            row["within_selectivity"] = tgt - by[sib]
        out.append(row)
    return pd.DataFrame(out)


def _hit(x: pd.Series) -> float:
    """Share > 0, ties count half (0.5 = condition-blind)."""
    x = x.dropna()
    return float(((x > 1e-6) + 0.5 * (x.abs() <= 1e-6)).mean()) if len(x) else np.nan


def summarize_metrics(em: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    from .evaluate import bootstrap_ci

    rows = []
    for (m, ed, lv), g in em.groupby(["method", "editor", "level"]):
        row = dict(method=m, editor=ed, level=lv, n_edits=len(g), n_anchors=g.anchor_id.nunique())
        for col, hit in [("selectivity", "hit_across"), ("within_selectivity", "hit_within")]:
            sub = g.dropna(subset=[col])
            h = sub.assign(outcome=(sub[col] > 1e-6).astype(float) + 0.5 * (sub[col].abs() <= 1e-6))
            mean, lo, hi, _ = bootstrap_ci(h, n_boot, seed)
            row |= {hit: mean, f"{hit}_lo": lo, f"{hit}_hi": hi, f"mean_{col}": float(sub[col].mean())}
        row["median_off_target_ratio"] = float(g.off_target_ratio.median())
        row["mean_target_rank"] = float(g.target_rank.mean())
        row["null_check"] = float((g.target_delta > 1e-6).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def cmd_score(data_dir: Path, out: Path, methods: str, levels: list[str],
              include_unchecked: bool = False, qc_rule: str = "strict",
              invariance: bool = False, editors: list[str] | None = None) -> None:
    from .embedders import build_methods
    from .run import collect, score_all, write_env

    out.mkdir(parents=True, exist_ok=True)
    write_env(out)
    specs, items, images, qc, passed = collect(data_dir, include_unchecked)
    if qc_rule == "category":
        recs = {r.pair_id: r for r in PairStore(data_dir).all()}
        qc["verdict_strict"] = qc.verdict
        qc["verdict"] = [category_verdict(recs[p].qc, a) for p, a in zip(qc.pair_id, qc.aspect)]
        passed = {(r.anchor_id, r.editor, r.aspect) for r in qc.itertuples()
                  if r.verdict == "pass" or (r.verdict == "unchecked" and include_unchecked)}
    qc.to_csv(out / "qc_table.csv", index=False)
    # the null edit is the drift baseline: keep it even when a judge flags drift (logged in qc_table)
    items = [i for i in items if (i.anchor_id, i.editor, i.aspect) in passed or i.aspect == "null"]
    if editors:
        items = [i for i in items if i.editor in editors]
    if not items:
        raise SystemExit("no edits passed QC")
    conds, todo = plan_all_conditions(specs, items, levels)
    if invariance:
        todo = pd.concat([todo, invariance_rows(specs, items, images, conds, levels)], ignore_index=True)
    scores = score_all(build_methods(methods.split(",")), images, conds, todo)
    scores.to_csv(out / "scores.csv", index=False)
    if invariance:
        inv = invariance_metrics(scores)
        inv.to_csv(out / "invariance.csv", index=False)
        print(inv.round(3).to_string(index=False))
        scores = scores[scores.editor != "nuisance"]
    em = edit_metrics(deltas(scores))
    em.to_csv(out / "edit_metrics.csv", index=False)
    summ = summarize_metrics(em)
    summ.to_csv(out / "summary.csv", index=False)
    per_cat = em.groupby(["method", "level", "category"]).agg(
        n=("edit", "size"), hit_across=("selectivity", _hit), hit_within=("within_selectivity", _hit),
        mean_target_rank=("target_rank", "mean")).reset_index()
    per_cat.to_csv(out / "per_category.csv", index=False)
    write_report(out, data_dir, specs, qc, summ, per_cat, methods, f"{','.join(levels)}  |  qc rule: {qc_rule}")


def write_report(out, data_dir, specs, qc, summ, per_cat, methods, levels) -> None:
    def md(df):
        if not len(df):
            return "(no rows)"
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        head = "| " + " | ".join(map(str, df.columns)) + " |"
        sep = "| " + " | ".join("---" for _ in df.columns) + " |"
        return "\n".join([head, sep] + ["| " + " | ".join(fmt(v) for v in r) + " |"
                                        for r in df.itertuples(index=False)])

    qc_tab = qc.groupby(["editor", "aspect"]).verdict.value_counts().unstack(fill_value=0).reset_index() \
        if len(qc) else qc
    n_specs = sum(1 for s in specs.values() if s.aspect in CAT_ASPECTS)
    text = [
        "# Category pilot report", "",
        f"methods: {methods}  |  levels: {levels}  |  specs: {n_specs} (drafted by "
        f"{SPEC_MODEL}, not reviewed by a person)", "",
        "delta = s(A, A0 | c) - s(A, B | c), similarity drop against the editor's own null edit.",
        "- hit_across: edit of category k moves condition k more than the median of the other "
        "categories' conditions (0.5 = condition-blind).",
        "- hit_within: condition on attribute a moves more for the edit of a than the condition on "
        "attribute b of the SAME category (the category-level limit).",
        "- median_off_target_ratio: mean |delta| of other-category conditions / |target delta| (lower is better).",
        "- mean_target_rank: rank of the target condition among all conditions (1 = moved most).",
        "- null_check: share of edits whose target delta is positive.", "",
        "## Summary", "", md(summ), "",
        "## Per category", "", md(per_cat), "",
        "## Edit QC", "", md(qc_tab), "",
    ]
    (out / "report.md").write_text("\n".join(text), encoding="utf-8")
    print(f"[score] report -> {out / 'report.md'}")


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["anchors", "draft", "edit", "qc", "score", "all"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="run folder for score / all")
    ap.add_argument("--n-anchors", type=int, default=8)
    ap.add_argument("--spec-model", default=os.environ.get("ARCHEXSIM_SPEC_MODEL") or SPEC_MODEL)
    ap.add_argument("--judges", default=os.environ.get("ARCHEXSIM_QC_JUDGES") or JUDGES)
    ap.add_argument("--editors", default="flux", help="flux (local GPU) or flux-or (OpenRouter)")
    ap.add_argument("--retry-failed-of", default="", help="edit step: only redo edits that failed QC with this editor")
    ap.add_argument("--anchor-backend", default="auto", choices=["auto", "local", "openrouter"])
    ap.add_argument("--methods", default="clip+textgap,siglip2+textgap,dinov2,qwen3vlemb,teacher-route,teacher-blind")
    ap.add_argument("--levels", default="L0,L1,L2,L3")
    ap.add_argument("--qc-rule", default="strict", choices=["strict", "category"])
    ap.add_argument("--invariance", action="store_true", help="score step: add nuisance images (case 1)")
    ap.add_argument("--score-editors", default="", help="score step: only these editors")
    ap.add_argument("--include-unchecked", action="store_true")
    ap.add_argument("--redo-qc", action="store_true")
    a = ap.parse_args()
    eds = [e for e in a.editors.split(",") if e]
    judges = [j for j in a.judges.split(",") if j]
    steps = ["anchors", "draft", "edit", "qc", "score"] if a.step == "all" else [a.step]
    for st in steps:
        print(f"=== catpilot {st}", flush=True)
        if st == "anchors":
            cmd_anchors(a.data_dir, a.n_anchors, backend=a.anchor_backend)
        elif st == "draft":
            cmd_draft(a.data_dir, a.spec_model)
        elif st == "edit":
            cmd_edit(a.data_dir, eds, a.retry_failed_of)
        elif st == "qc":
            cmd_qc(a.data_dir, judges, a.redo_qc)
        else:
            if not a.out:
                raise SystemExit("--out is required for score")
            cmd_score(a.data_dir, a.out, a.methods, a.levels.split(","), a.include_unchecked, a.qc_rule,
                      a.invariance, [e for e in a.score_editors.split(",") if e])


if __name__ == "__main__":
    main()
