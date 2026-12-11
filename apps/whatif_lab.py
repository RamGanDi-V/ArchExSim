"""What-if lab: edit a case photo together, look at every result, keep a record.

A tab of the workbench (``apps/workbench.py``) and also runnable on its own:

    python apps/whatif_lab.py                     # http://127.0.0.1:7861, this computer only

Flow: pick the photo (a case image or an upload) -> optionally paint the region ->
name the feature the court pointed at and write the instruction (an MLLM can fit it to
the photo) -> run several OpenRouter image models and seeds at once -> compare each
result with the photo -> mark it (done / partly / not done / side effects) with a note ->
optionally use a result as the input of the next edit.

Privacy: case photos are internal. Inputs and outputs are written only under
``$ARCHEXSIM_CASE_DIR/whatif_lab`` (a private Drive folder), never into the repository.
Do not open this tab with ``--share`` while case photos are loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from archexsim.editors.openrouter import OpenRouterEditor

KINDS = {
    "removal": "제거: 법원이 닮았다고 본 특징을 지움",
    "transplant": "이식: 다르다고 본 부분을 원고 쪽 모양으로",
    "irrelevant": "무관: 날씨·빛만 바꿈 (대조군)",
    "null": "null: 아무것도 바꾸지 않음 (대조군)",
    "free": "자유 편집",
}
DEFAULT_MODELS = ["black-forest-labs/flux.2-klein-4b", "google/gemini-nano-banana-3"]
VERDICTS = ["바뀜", "일부만", "안 바뀜", "부작용 있음"]
KEEP_REST = (" Keep everything else identical: camera viewpoint, lighting, weather, surroundings, "
             "signage text, colors, materials and all other facade elements.")
KEEP_BUILDING = " Keep the building, the camera viewpoint and the framing identical."
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def case_dir() -> Path | None:
    p = os.environ.get("ARCHEXSIM_CASE_DIR")
    return Path(p) if p else None


def lab_dir() -> Path:
    c = case_dir()
    if c is None:
        raise gr.Error("ARCHEXSIM_CASE_DIR is not set: the lab writes only into the private case folder.")
    d = c / "whatif_lab"
    d.mkdir(parents=True, exist_ok=True)
    return d


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:60]


def append(name: str, rec: dict) -> None:
    with open(lab_dir() / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read(name: str) -> list[dict]:
    p = lab_dir() / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def base_choices() -> list[str]:
    c = case_dir()
    if c is None or not c.exists():
        return []
    out = []
    for p in sorted(c.rglob("*")):
        rel = p.relative_to(c).as_posix()
        if (p.suffix.lower() in IMG_EXT and p.stat().st_size > 15_000
                and not rel.startswith(("whatif/", "whatif_lab/")) and "/mass/" not in rel):
            out.append(rel)
    # results kept in the lab can be bases too
    for r in read("results.jsonl") if (c / "whatif_lab").exists() else []:
        if r.get("path"):
            out.append("whatif_lab/" + r["path"])
    return out


def instruction_to_send(kind: str, text: str, keep_rest: bool) -> str:
    text = (text or "").strip()
    if not keep_rest or kind in ("null", "free"):
        return text
    return text + (KEEP_BUILDING if kind == "irrelevant" else KEEP_REST)


def mask_from_editor(value) -> Image.Image | None:
    if not value or not value.get("layers"):
        return None
    acc = None
    for layer in value["layers"]:
        if layer is None:
            continue
        arr = np.asarray(layer)
        alpha = arr[..., 3] if arr.ndim == 3 and arr.shape[-1] == 4 else (arr.max(axis=-1) if arr.ndim == 3 else arr)
        acc = alpha if acc is None else np.maximum(acc, alpha)
    if acc is None or acc.max() == 0:
        return None
    return Image.fromarray(((acc > 0) * 255).astype(np.uint8), mode="L")


# ---------- handlers ----------
def load_base(rel: str | None):
    if not rel:
        return None, None, "", None
    p = case_dir() / rel
    img = Image.open(p).convert("RGB")
    info = f"`{rel}` · {img.size[0]}×{img.size[1]}"
    parent = None
    if rel.startswith("whatif_lab/"):
        parent = next((r["result_id"] for r in read("results.jsonl") if "whatif_lab/" + r["path"] == rel), None)
        info += f" · 이전 결과 {parent}" if parent else ""
    return {"background": img, "layers": [], "composite": img}, img, info, parent


def use_upload(img):
    if img is None:
        raise gr.Error("사진을 먼저 올려 주세요.")
    img = (Image.fromarray(img) if isinstance(img, np.ndarray) else img).convert("RGB")
    d = lab_dir() / "inputs"
    d.mkdir(exist_ok=True)
    tmp = d / f"upload_{uuid.uuid4().hex[:8]}.png"
    img.save(tmp)
    final = d / f"upload_{sha(tmp)[:12]}.png"
    tmp.replace(final) if not final.exists() else tmp.unlink()
    rel = final.relative_to(case_dir()).as_posix()
    canvas, base, info, parent = load_base(rel)
    return canvas, base, info, parent, gr.update(choices=base_choices(), value=rel)


def refine(base, feature, kind, instr, model):
    if base is None:
        raise gr.Error("원본 사진을 먼저 고르세요.")
    from archexsim.poc.case_whatif import ask_spec_model

    try:
        d = ask_spec_model(model, base, {"court": feature or "(none)", "instruction": instr or ""})
    except Exception as e:  # noqa: BLE001
        raise gr.Error(str(e)) from e
    note = "" if d["feasible"] and d["target_visible"] else f"⚠ 모델 판단: 편집하기 어려움 ({d['why_not']})"
    return d["instruction"], note


def generate(base, base_rel, parent, canvas, feature, condition, kind, instr, keep_rest,
             models, extra_models, n_seeds, seed0, progress=gr.Progress()):
    if base is None:
        raise gr.Error("원본 사진을 먼저 고르세요.")
    model_ids = list(models or []) + [m.strip() for m in (extra_models or "").split(",") if m.strip()]
    if not model_ids:
        raise gr.Error("모델을 하나 이상 고르세요.")
    sent = instruction_to_send(kind, instr if kind != "null" else (instr or "Return this exact image unchanged."), keep_rest)
    if not sent:
        raise gr.Error("지시문을 적어 주세요.")
    mask = mask_from_editor(canvas)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    rdir = lab_dir() / "runs" / run_id
    rdir.mkdir(parents=True)
    if mask is not None:
        mask.save(rdir / "mask.png")
    jobs = [(m, int(seed0) + i) for m in model_ids for i in range(int(n_seeds))]

    def one(job):
        m, s = job
        try:
            res = OpenRouterEditor(model=m).edit(base, sent, mask=mask, seed=s)
            name = f"{slug(m)}__s{s}.png"
            res.image.save(rdir / name)
            return {"model": m, "seed": s, "path": f"runs/{run_id}/{name}", "model_version": res.model_version,
                    "usage_restriction": res.usage_restriction, "error": None}
        except Exception as e:  # noqa: BLE001
            return {"model": m, "seed": s, "path": None, "error": str(e)[:300]}

    out = []
    with ThreadPoolExecutor(max_workers=min(6, len(jobs))) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            progress((i + 1) / len(jobs), desc=f"{r['model']} s{r['seed']}")
            out.append(r)
    run = {"run_id": run_id, "created": now(), "base": base_rel, "parent_result": parent,
           "feature": feature, "condition": condition, "kind": kind, "instruction": instr,
           "sent_instruction": sent, "mask": (rdir / "mask.png").exists(), "models": model_ids,
           "n_seeds": int(n_seeds)}
    append("runs.jsonl", run)
    results = []
    for r in out:
        rec = {"result_id": f"{run_id}/{slug(r['model'])}__s{r['seed']}", "run_id": run_id, **r}
        append("results.jsonl", rec)
        results.append(rec)
    ok = [r for r in results if r["path"]]
    gallery = [(str(lab_dir() / r["path"]), f"{r['model'].split('/')[-1]} · s{r['seed']}") for r in ok]
    errs = "\n".join(f"- {r['model']} s{r['seed']}: {r['error']}" for r in results if r["error"])
    msg = f"**{run_id}**: {len(ok)}/{len(results)}장 생성. 아래에서 한 장씩 눌러 원본과 비교하고 판정해 주세요."
    if errs:
        msg += "\n\n실패:\n" + errs
    return gallery, ok, msg, None, None, ""


def pick(results, base, evt: gr.SelectData):
    r = results[evt.index]
    img = Image.open(lab_dir() / r["path"]).convert("RGB")
    rev = {x["result_id"]: x for x in read("reviews.jsonl")}.get(r["result_id"], {})
    head = f"**{r['model']}** · seed {r['seed']} · `{r['result_id']}`"
    return (base, img), r, head, gr.update(value=rev.get("verdict")), rev.get("note", "")


def save_review(sel, verdict, note):
    if not sel:
        raise gr.Error("결과를 먼저 고르세요.")
    if not verdict:
        raise gr.Error("판정을 고르세요.")
    append("reviews.jsonl", {"result_id": sel["result_id"], "verdict": verdict, "note": note,
                             "reviewed": now()})
    return f"저장: {sel['result_id']} → {verdict}", history()


def use_as_base(sel):
    if not sel:
        raise gr.Error("결과를 먼저 고르세요.")
    rel = "whatif_lab/" + sel["path"]
    canvas, base, info, parent = load_base(rel)
    return canvas, base, info, parent, gr.update(choices=base_choices(), value=rel)


def run_choices() -> list[tuple[str, str]]:
    try:
        runs = read("runs.jsonl")
    except gr.Error:
        return []
    return [(f"{r['run_id']} · {r.get('kind', '')} · {(r.get('feature') or r.get('instruction', ''))[:50]}",
             r["run_id"]) for r in reversed(runs)]


def load_run(run_id):
    if not run_id:
        raise gr.Error("실행을 고르세요.")
    run = next(r for r in read("runs.jsonl") if r["run_id"] == run_id)
    results = [r for r in read("results.jsonl") if r["run_id"] == run_id and r["path"]]
    gallery = [(str(lab_dir() / r["path"]), f"{r['model'].split('/')[-1]} · s{r['seed']}") for r in results]
    canvas, base, info, parent = load_base(run["base"]) if run.get("base") else (None, None, "", None)
    msg = f"**{run_id}** 불러옴: {len(results)}장. 지시문: {run.get('sent_instruction', '')}"
    return (gallery, results, msg, canvas, base, info, parent, gr.update(value=run.get("base")),
            run.get("feature", ""), run.get("condition", ""), run.get("kind", "free"), run.get("instruction", ""))


HIST_COLS =["result_id", "model", "seed", "kind", "feature", "verdict", "note", "instruction"]


def history():
    try:
        runs = {r["run_id"]: r for r in read("runs.jsonl")}
        revs = {x["result_id"]: x for x in read("reviews.jsonl")}
        rows = []
        for r in reversed(read("results.jsonl")):
            run = runs.get(r["run_id"], {})
            rv = revs.get(r["result_id"], {})
            rows.append([r["result_id"], r["model"].split("/")[-1], r["seed"], run.get("kind", ""),
                         run.get("feature", ""), rv.get("verdict", "" if r["path"] else "오류"),
                         rv.get("note", r.get("error") or ""), run.get("instruction", "")])
        return rows
    except gr.Error:
        return []


def build_tab() -> dict:
    """Add the lab's components to the current gr.Blocks context. Returns the handles another tab
    needs (the "send to compare" button, the original and the picked result, the criterion)."""
    cd = case_dir()
    gr.Markdown(
        "### 판례 what-if 편집 실험실\n"
        "사진 한 장에 가정 편집을 여러 모델·시드로 한꺼번에 돌려 보고, 원본과 나란히 비교해 판정을 남겨요. "
        "모든 이미지와 기록은 비공개 폴더 "
        f"`{cd / 'whatif_lab' if cd else '(ARCHEXSIM_CASE_DIR 미설정)'}`에만 저장돼요. "
        "판례 사진이 있으니 이 화면은 공유 링크(`--share`)로 열지 마세요.")
    base_state = gr.State(None)
    parent_state = gr.State(None)
    results_state = gr.State([])
    sel_state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Row():
                base_dd = gr.Dropdown(base_choices(), value=None, label="원본 사진 (비공개 판례 폴더)", scale=4)
                base_refresh = gr.Button("목록 새로고침", size="sm", scale=1)
            base_info = gr.Markdown()
            canvas = gr.ImageEditor(label="선택: 바꿀 부분을 칠하면 마스크로 함께 보내요", type="numpy",
                                    brush=gr.Brush(colors=["#ff0000"]), eraser=gr.Eraser(), layers=True)
            with gr.Accordion("다른 사진 올리기", open=False):
                upload = gr.Image(type="pil", label="사진")
                upload_btn = gr.Button("이 사진을 원본으로 (비공개 폴더에 저장)")
        with gr.Column(scale=2):
            feature = gr.Textbox(label="법원이 짚은 특징 (기록용, MLLM 다듬기에 씀)", lines=2,
                                 placeholder="예: 시각적으로 분리된 상하부 매스")
            condition = gr.Textbox(label="채점용 기준 문장 (선택)",
                                   placeholder="예: visually separated lower and upper masses")
            kind = gr.Radio([(v, k) for k, v in KINDS.items()], value="removal", label="편집 종류")
            instr = gr.Textbox(label="지시문 (영어 권장)", lines=5)
            keep = gr.Checkbox(True, label="'나머지는 그대로' 문장을 자동으로 붙이기")
            with gr.Row():
                spec_model = gr.Textbox(os.environ.get("ARCHEXSIM_SPEC_MODEL", "google/gemini-4-neon"),
                                        label="다듬기 모델", scale=3)
                refine_btn = gr.Button("MLLM으로 이 사진에 맞게 다듬기", scale=2)
            refine_note = gr.Markdown()
            models = gr.CheckboxGroup(DEFAULT_MODELS, value=DEFAULT_MODELS, label="편집 모델 (OpenRouter)")
            extra = gr.Textbox(label="다른 OpenRouter 이미지 모델 id (쉼표로 구분)")
            with gr.Row():
                n_seeds = gr.Slider(1, 4, value=2, step=1, label="모델당 장 수")
                seed0 = gr.Number(1, precision=0, label="첫 시드")
            go = gr.Button("생성", variant="primary")
    with gr.Row():
        run_dd = gr.Dropdown(run_choices(), value=None, label="지난 실행 다시 보기", scale=4)
        run_load = gr.Button("불러오기", size="sm", scale=1)
    run_msg = gr.Markdown()
    gallery = gr.Gallery(label="결과 (눌러서 비교)", columns=4, height=360, allow_preview=False)
    with gr.Row():
        with gr.Column(scale=3):
            slider = gr.ImageSlider(label="원본 | 결과 (끌어서 비교)", type="pil")
        with gr.Column(scale=2):
            sel_head = gr.Markdown("결과를 하나 고르세요.")
            verdict = gr.Radio(VERDICTS, label="판정: 지시한 변화가 됐나요?")
            note = gr.Textbox(label="메모 (무엇이 바뀌었고 무엇이 안 바뀌었나)", lines=3)
            with gr.Row():
                save_btn = gr.Button("판정 저장", variant="primary")
                chain_btn = gr.Button("이 결과를 다음 편집의 원본으로")
            to_compare = gr.Button("원본(A)과 이 결과(B)를 비교 탭으로", variant="secondary")
            save_msg = gr.Markdown()
    with gr.Accordion("기록", open=False):
        hist_refresh = gr.Button("새로고침", size="sm")
        hist = gr.Dataframe(history(), headers=HIST_COLS, interactive=False, wrap=True)

    base_refresh.click(lambda: gr.update(choices=base_choices()), None, base_dd)
    base_dd.change(load_base, base_dd, [canvas, base_state, base_info, parent_state])
    upload_btn.click(use_upload, upload, [canvas, base_state, base_info, parent_state, base_dd])
    refine_btn.click(refine, [base_state, feature, kind, instr, spec_model], [instr, refine_note])
    go.click(generate, [base_state, base_dd, parent_state, canvas, feature, condition, kind, instr, keep,
                        models, extra, n_seeds, seed0],
             [gallery, results_state, run_msg, sel_state, slider, sel_head]
             ).then(lambda: gr.update(choices=run_choices()), None, run_dd)
    gallery.select(pick, [results_state, base_state], [slider, sel_state, sel_head, verdict, note])
    save_btn.click(save_review, [sel_state, verdict, note], [save_msg, hist])
    chain_btn.click(use_as_base, sel_state, [canvas, base_state, base_info, parent_state, base_dd])
    hist_refresh.click(history, None, hist)
    run_load.click(load_run, run_dd,
                   [gallery, results_state, run_msg, canvas, base_state, base_info, parent_state, base_dd,
                    feature, condition, kind, instr])
    return {"to_compare": to_compare, "base": base_state, "base_rel": base_dd, "sel": sel_state,
            "condition": condition, "feature": feature}


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7861)
    args = p.parse_args()
    with gr.Blocks(title="ArchExSim what-if lab") as demo:
        build_tab()
    # local only: case photos must not go out through a share link
    demo.launch(server_name="127.0.0.1", server_port=args.port,
                allowed_paths=[str(case_dir())] if case_dir() else None)


if __name__ == "__main__":
    from archexsim.config import get_settings  # noqa: F401  (loads .env)

    main()
