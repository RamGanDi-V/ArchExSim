"""ArchExSim workbench: build and inspect counterfactual facade pairs.

Run locally:   python apps/workbench.py
Run on Colab:  see notebooks/colab_workbench.ipynb (opens a share link)

Tabs
  1. Anchors  - add anchor images with source + license
  2. Edit     - aspect + instruction (+ optional mask) -> edit / null edit -> side by side
                -> QC and baseline scores -> accept / reject
  3. Compare  - two images + condition sentence -> scores (seed of the public demo)
  4. Pairs    - browse recorded pairs
  5. 판례 what-if - edit a private case photo with several OpenRouter models at once, compare,
                 mark each result, chain edits (apps/whatif_lab.py; local only, no --share)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import gradio as gr
import numpy as np
from PIL import Image

from archexsim.anchors import Anchor, AnchorStore
from archexsim.aspects import ASPECTS
from archexsim.config import get_settings
from archexsim.editors import REGISTRY as EDITORS, get_editor
from archexsim.pairs import PairStore
from archexsim.pipeline import make_pair
from archexsim.qc import run_qc
from archexsim.scorers import REGISTRY as SCORERS, get_scorer

S = get_settings()
ANCHORS = AnchorStore(S.data_dir)
PAIRS = PairStore(S.data_dir)
ASPECT_CHOICES = [(f"{a.label} - {a.description}", a.key) for a in ASPECTS.values()]


# ---------- helpers ----------
def anchor_choices():
    return [f"{a.id}  [{a.license}]" for a in ANCHORS.list()]


def _anchor_id(choice: str | None) -> str | None:
    return choice.split()[0] if choice else None


def mask_from_editor(value) -> Image.Image | None:
    """Union of the painted layers' alpha in a gr.ImageEditor value -> L mask."""
    if not value or not value.get("layers"):
        return None
    acc = None
    for layer in value["layers"]:
        if layer is None:
            continue
        arr = np.asarray(Image.fromarray(layer) if isinstance(layer, np.ndarray) else layer)
        alpha = arr[..., 3] if arr.ndim == 3 and arr.shape[-1] == 4 else (arr.max(axis=-1) if arr.ndim == 3 else arr)
        acc = alpha if acc is None else np.maximum(acc, alpha)
    if acc is None or acc.max() == 0:
        return None
    return Image.fromarray(((acc > 0) * 255).astype(np.uint8), mode="L")


def editor_status(name: str) -> str:
    ed = get_editor(name)
    ok, why = ed.available()
    return f"{'Ready' if ok else 'Not available'}: {why or ed.terms_note}"


def scorer_status() -> str:
    lines = []
    for n in SCORERS:
        ok, why = get_scorer(n).available()
        lines.append(f"- {n}: {'ready' if ok else why}")
    return "\n".join(lines)


def compute_scores(a: Image.Image, b: Image.Image, condition: str, names: list[str]) -> dict:
    out = {}
    for n in names:
        sc = get_scorer(n)
        ok, why = sc.available()
        if not ok:
            out[n] = {"error": why}
            continue
        try:
            out[n] = sc.score(a, b, condition or None).to_record()
        except Exception as e:  # noqa: BLE001
            out[n] = {"error": str(e)}
    return out


# ---------- tab 1: anchors ----------
def add_anchor(img, aid, license_, source, author, title, building):
    if img is None or not aid:
        raise gr.Error("Image and id are required.")
    a = ANCHORS.add(Image.fromarray(img) if isinstance(img, np.ndarray) else img,
                    Anchor(id=aid.strip(), path="", source_url=source, license=license_,
                           author=author, title=title, building_id=building))
    warn = "" if a.public_ok else " (license not in the public list: will not be shown in a public demo)"
    return f"Added {a.id}{warn}", gr.update(choices=anchor_choices(), value=f"{a.id}  [{a.license}]")


# ---------- tab 2: edit ----------
def load_anchor(choice):
    aid = _anchor_id(choice)
    if not aid:
        return None, None, ""
    a = ANCHORS.get(aid)
    img = ANCHORS.load_image(a)
    meta = json.dumps(a.to_dict(), ensure_ascii=False, indent=1)
    return {"background": img, "layers": [], "composite": img}, img, meta


def fill_template(aspect):
    return ASPECTS[aspect].template


def run_edit(choice, editor_value, aspect, instruction, editor_name, seed, composite, notes, null=False):
    aid = _anchor_id(choice)
    if not aid:
        raise gr.Error("Pick an anchor first.")
    a = ANCHORS.get(aid)
    img = ANCHORS.load_image(a)
    mask = None if null else mask_from_editor(editor_value)
    if null:
        aspect, instruction = "null", ASPECTS["null"].template
    try:
        rec, out = make_pair(PAIRS, a, img, editor_name, aspect, instruction, mask=mask,
                             composite=composite, seed=int(seed) if seed is not None else None,
                             notes=notes)
    except Exception as e:  # noqa: BLE001
        raise gr.Error(str(e)) from e
    return (img, out), rec.pair_id, json.dumps(asdict(rec), ensure_ascii=False, indent=1)


def run_qc_scores(pair_id, condition, scorer_names, use_judges):
    if not pair_id:
        raise gr.Error("Run an edit first.")
    rec = PAIRS.get(pair_id)
    a, b = PAIRS.load(rec.anchor_path), PAIRS.load(rec.edited_path)
    mask = PAIRS.load(rec.mask_path).convert("L") if rec.mask_path else None
    qc = run_qc(a, b, rec.aspect, rec.instruction, mask=mask, use_judges=use_judges)
    scores = compute_scores(a, b, condition or rec.instruction, scorer_names)
    rec = PAIRS.update(pair_id, qc=qc, scores=scores)
    return json.dumps(asdict(rec), ensure_ascii=False, indent=1)


def set_status(pair_id, status):
    if not pair_id:
        raise gr.Error("No pair selected.")
    rec = PAIRS.update(pair_id, status=status)
    return json.dumps(asdict(rec), ensure_ascii=False, indent=1)


# ---------- tab 3: compare ----------
def compare(a, b, condition, names):
    if a is None or b is None:
        raise gr.Error("Upload both images.")
    return compute_scores(a, b, condition, names)


# ---------- tab 4: pairs ----------
COLS = ["pair_id", "created_at", "anchor_id", "aspect", "editor", "model_id",
        "usage_restriction", "anchor_license", "status", "instruction"]


def pairs_table():
    return [[getattr(r, c) for c in COLS] for r in sorted(PAIRS.all(), key=lambda r: r.created_at, reverse=True)]


def show_pair(pair_id):
    if not pair_id:
        return None, ""
    rec = PAIRS.get(pair_id.strip())
    return ((PAIRS.load(rec.anchor_path), PAIRS.load(rec.edited_path)),
            json.dumps(asdict(rec), ensure_ascii=False, indent=1))


def build() -> gr.Blocks:
    with gr.Blocks(title="ArchExSim workbench") as demo:
        gr.Markdown("## ArchExSim workbench\nCounterfactual facade pairs for evaluation. "
                    f"Data folder: `{S.data_dir}`")
        with gr.Tab("1. Anchors"):
            with gr.Row():
                up = gr.Image(label="Anchor image", type="pil")
                with gr.Column():
                    aid = gr.Textbox(label="id (e.g. gldv2_<image id>)")
                    lic = gr.Dropdown(["CC0", "CC BY 2.0", "CC BY 4.0", "own", "unknown"],
                                      value="CC BY 4.0", label="License", allow_custom_value=True)
                    src = gr.Textbox(label="Source URL")
                    auth = gr.Textbox(label="Author / attribution")
                    ttl = gr.Textbox(label="Title")
                    bld = gr.Textbox(label="Building id (for building-level splits)")
                    add_btn = gr.Button("Add anchor", variant="primary")
                    add_msg = gr.Markdown()

        with gr.Tab("2. Edit"):
            with gr.Row():
                anchor_dd = gr.Dropdown(anchor_choices(), label="Anchor")
                refresh = gr.Button("Refresh list", size="sm")
            with gr.Row():
                with gr.Column(scale=3):
                    canvas = gr.ImageEditor(label="Optional mask: paint the region to change",
                                            type="numpy", brush=gr.Brush(colors=["#ff0000"]),
                                            eraser=gr.Eraser(), layers=True)
                    anchor_meta = gr.Code(label="Anchor metadata", language="json")
                with gr.Column(scale=2):
                    aspect = gr.Radio(ASPECT_CHOICES, value="material", label="Aspect (change one thing)")
                    instr = gr.Textbox(ASPECTS["material"].template, lines=4, label="Instruction")
                    ed_name = gr.Dropdown(list(EDITORS), value=list(EDITORS)[0], label="Editor")
                    ed_stat = gr.Markdown(editor_status(list(EDITORS)[0]))
                    seed = gr.Number(0, precision=0, label="Seed")
                    comp = gr.Checkbox(True, label="Keep pixels outside the mask (composite)")
                    notes = gr.Textbox(label="Notes", lines=1)
                    with gr.Row():
                        go = gr.Button("Run edit", variant="primary")
                        go_null = gr.Button("Run null edit")
            pair_view = gr.ImageSlider(label="Anchor | edited (drag to compare)", type="pil")
            pair_id = gr.Textbox(label="pair_id", interactive=False)
            with gr.Row():
                cond = gr.Textbox(label="Condition for scorers (default: the instruction)")
                sc_names = gr.CheckboxGroup(list(SCORERS), value=["clip", "dinov2"], label="Baseline scorers")
                judges = gr.Checkbox(False, label="Run MLLM judges (API cost)")
            with gr.Row():
                qc_btn = gr.Button("Run QC + scores")
                acc = gr.Button("Accept")
                rej = gr.Button("Reject", variant="stop")
            rec_json = gr.Code(label="Pair record", language="json")
            anchor_hidden = gr.Image(visible=False, type="pil")

        with gr.Tab("3. Compare"):
            gr.Markdown("Two images + a condition sentence -> similarity per scorer. "
                        "This tab grows into the public demo.")
            with gr.Row():
                ca = gr.Image(label="A (reference)", type="pil")
                cb = gr.Image(label="B (compared)", type="pil")
            ccond = gr.Textbox(label="Condition (e.g. 'the arrangement of the windows')")
            cnames = gr.CheckboxGroup(list(SCORERS), value=["clip", "dinov2"], label="Scorers")
            cbtn = gr.Button("Compare", variant="primary")
            cout = gr.JSON(label="Scores")
            gr.Markdown(scorer_status())

        with gr.Tab("4. Pairs"):
            prefresh = gr.Button("Refresh", size="sm")
            table = gr.Dataframe(pairs_table(), headers=COLS, interactive=False, wrap=True)
            pid = gr.Textbox(label="pair_id to view")
            pview = gr.ImageSlider(type="pil")
            pjson = gr.Code(language="json")

        with gr.Tab("5. 판례 what-if"):
            from whatif_lab import build_tab  # apps/ is on sys.path when run as a script

            build_tab()

        # wiring
        add_btn.click(add_anchor, [up, aid, lic, src, auth, ttl, bld], [add_msg, anchor_dd])
        refresh.click(lambda: gr.update(choices=anchor_choices()), None, anchor_dd)
        anchor_dd.change(load_anchor, anchor_dd, [canvas, anchor_hidden, anchor_meta])
        aspect.change(fill_template, aspect, instr)
        ed_name.change(editor_status, ed_name, ed_stat)
        go.click(lambda *a: run_edit(*a, null=False),
                 [anchor_dd, canvas, aspect, instr, ed_name, seed, comp, notes],
                 [pair_view, pair_id, rec_json])
        go_null.click(lambda *a: run_edit(*a, null=True),
                      [anchor_dd, canvas, aspect, instr, ed_name, seed, comp, notes],
                      [pair_view, pair_id, rec_json])
        qc_btn.click(run_qc_scores, [pair_id, cond, sc_names, judges], rec_json)
        acc.click(lambda p: set_status(p, "accepted"), pair_id, rec_json)
        rej.click(lambda p: set_status(p, "rejected"), pair_id, rec_json)
        cbtn.click(compare, [ca, cb, ccond, cnames], cout)
        prefresh.click(pairs_table, None, table)
        pid.submit(show_pair, pid, [pview, pjson])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--share", action="store_true", help="public Gradio link (Colab)")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--auth", default=None, help="user:password for the shared link")
    args = p.parse_args()
    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    build().launch(share=args.share, server_port=args.port, auth=auth)


if __name__ == "__main__":
    main()
