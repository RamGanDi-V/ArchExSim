"""ArchSim lab: make images, judge them, compare them criterion by criterion, keep a record.

    python apps/lab.py                 # http://127.0.0.1:7862, this computer only
    scripts\\run_lab.ps1                # Windows: venv + env vars + open the browser

Tabs
  1. 이미지 만들기·판정 - the what-if edit lab (apps/whatif_lab.py): several OpenRouter models and
     seeds at once, compare with the original, mark each result; send original + result to tab 2.
  2. 표현 단위 비교    - image A, image B, one criterion sentence per line; tick baselines on/off and
     the grid re-computes (embeddings are cached, so switching is quick). Optional reference images
     give B's rank among them. Heavy methods can go to the Colab runner instead.
  3. 실험 기록         - every comparison (local or Colab) as one line; open any of them again.

Records and stored images live in the lab dir (see archexsim.lab.compare), outside the repository.
With case photos loaded never open this with a share link.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # apps/ on the path for whatif_lab

from archexsim.config import get_settings  # noqa: E402,F401  (loads .env)
from archexsim.lab import colab, compare, explain  # noqa: E402

LAB = compare.Lab(keep_loaded=bool(os.environ.get("ARCHEXSIM_LAB_KEEP_LOADED")))
RUNNERS = ["runner", "runner_l4"]


def _pil(x):
    if x is None:
        return None
    return (Image.fromarray(x) if isinstance(x, np.ndarray) else x).convert("RGB")


def method_choices():
    return [(f"{label} · {where}", key) for key, (label, where, _) in compare.METHODS.items()]


def _refs(files):
    out = []
    for f in files or []:
        p = getattr(f, "name", f)
        try:
            out.append(Image.open(p).convert("RGB"))
        except Exception:  # noqa: BLE001
            pass
    return out


def show(rec: dict):
    h, rows = compare.pivot(rec, "score")
    _, ranks = compare.pivot(rec, "crit_rank")
    has_ref = any(r.get("b_rank") for r in rec["rows"])
    _, brank = compare.pivot(rec, "b_rank") if has_ref else (h, [])
    msg = f"**{rec['run_id']}** · " + " · ".join(f"{k} {v}s" for k, v in rec.get("seconds", {}).items())
    if rec.get("errors"):
        msg += "\n\n실패한 방법:\n" + "\n".join(f"- `{k}`: {v}" for k, v in rec["errors"].items())
    return (gr.update(value=rows, headers=h), gr.update(value=ranks, headers=h),
            gr.update(value=brank, headers=h, visible=has_ref), compare.evidence_md(rec), msg)


def run_compare(a, b, crit_text, methods, ref_files, note, src_a, src_b, progress=gr.Progress()):
    a, b = _pil(a), _pil(b)
    if a is None or b is None:
        raise gr.Error("이미지 A와 B를 넣어 주세요.")
    if not methods:
        raise gr.Error("방법을 하나 이상 켜 주세요.")
    crits = compare.parse_criteria(crit_text)
    rec = LAB.compare(a, b, crits, list(methods), _refs(ref_files),
                      {"A": src_a or {"from": "upload"}, "B": src_b or {"from": "upload"}}, note or "", progress)
    rec = compare.asdict(rec)
    return (*show(rec), gr.update(value=compare.runs_table(compare.read_runs())),
            gr.update(choices=run_choices()))


def maybe_rerun(auto, a, b, crit_text, methods, ref_files, note, src_a, src_b, progress=gr.Progress()):
    if not auto or a is None or b is None or not methods:
        return [gr.skip()] * 7
    return run_compare(a, b, crit_text, methods, ref_files, note, src_a, src_b, progress)


def send_colab(a, b, crit_text, methods, ref_files, note, src_a, src_b, runner_name):
    a, b = _pil(a), _pil(b)
    if a is None or b is None or not methods:
        raise gr.Error("이미지 A, B와 방법을 먼저 정해 주세요.")
    try:
        root = colab.runner_local().parent / runner_name
        jid = colab.send(a, b, compare.parse_criteria(crit_text), list(methods), _refs(ref_files),
                         {"A": src_a or {"from": "upload"}, "B": src_b or {"from": "upload"}}, note or "", root)
    except Exception as e:  # noqa: BLE001
        raise gr.Error(str(e)) from e
    return (f"Colab 대기열에 넣었어요: `{jid}` ({runner_name}). 러너가 켜져 있어야 돌아가요. "
            "끝나면 '실험 기록' 탭에서 'Colab 결과 가져오기'를 누르세요.")


def run_choices():
    return [(f"{r[0]} · {r[3]} · {r[6]}"[:110], r[0]) for r in compare.runs_table(compare.read_runs())]


def load_run(run_id):
    if not run_id:
        raise gr.Error("실행을 고르세요.")
    rec = next(r for r in compare.read_runs() if r["run_id"] == run_id)
    try:
        a, b = compare.load_image(rec["a"]["id"]), compare.load_image(rec["b"]["id"])
    except FileNotFoundError:
        a = b = None
    return (a, b, *show(rec), "\n".join(rec["criteria"]), [x["key"] for x in rec["methods"]], rec.get("note", ""))


def collect_colab():
    msgs = []
    for name in RUNNERS:
        try:
            root = colab.runner_local().parent / name
            n = colab.collect(root)
            st = colab.status(root)
            waiting = [s["id"] for s in st if s["state"] in ("jobs", "running")]
            msgs.append(f"{name}: {n}개 가져옴" + (f", 대기·실행 중 {len(waiting)}개" if waiting else ""))
        except Exception as e:  # noqa: BLE001
            msgs.append(f"{name}: {e}")
    return " · ".join(msgs), gr.update(value=compare.runs_table(compare.read_runs())), gr.update(choices=run_choices())


def from_whatif(base, base_rel, sel, condition, feature):
    if base is None or not sel:
        raise gr.Error("편집 결과를 하나 먼저 고르세요.")
    from whatif_lab import lab_dir as wl_dir  # noqa: PLC0415

    b = Image.open(wl_dir() / sel["path"]).convert("RGB")
    crit = condition or feature or ""
    return (base, b, crit, {"from": "case", "path": base_rel},
            {"from": "whatif", "result_id": sel["result_id"], "model": sel.get("model"),
             "mask": f"runs/{sel['run_id']}/mask.png" if (wl_dir() / "runs" / sel.get("run_id", "-") / "mask.png").exists()
             else None},
            gr.Tabs(selected="compare"))


def run_explain(a, b, crit_choice, mode, method, layers, query, contrast, grid, occ_sign, mask_up, src_a, src_b,
                progress=gr.Progress()):
    a, b = _pil(a), _pil(b)
    if a is None or b is None:
        raise gr.Error("이미지 A와 B를 넣어 주세요.")
    if not crit_choice:
        raise gr.Error("하이라이트할 기준 문장을 고르세요.")
    mask = _pil(mask_up)
    if mask is None and src_b and src_b.get("mask"):
        from whatif_lab import lab_dir as wl_dir  # noqa: PLC0415

        mask = Image.open(wl_dir() / src_b["mask"])
    if mode == "attention" and not method.startswith("dior"):
        method = "dior-q3-2b"
    progress(0.1, desc=explain.MODES[mode])
    try:
        r = explain.explain(LAB, a, b, crit_choice, method, mode, int(grid), mask,
                            {"A": src_a or {}, "B": src_b or {}}, layers, query, bool(contrast), occ_sign)
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"{type(e).__name__}: {e}"[:400]) from e
    lines = [f"**{r['run_id']}** · {explain.MODES[mode]} · `{r['method']}` · {r['seconds']}s"]
    if r.get("info"):
        lines.append(r["info"])
    if r.get("score") is not None:
        lines.append(f"sim(A, B | 문장) = {r['score']:.4f}")
    mo = r.get("mask_overlap_b")
    if mo:
        lines.append(f"편집 영역(마스크) 겹침, B: 지도 질량의 {mo['share_in_mask']:.0%}가 마스크 안 "
                     f"(마스크 면적 {mo['mask_area']:.0%}, lift {mo['lift']}; 1보다 크면 편집 부위를 가리킴)")
    return r["overlay_a"], r["overlay_b"], "\n\n".join(lines)


def crit_options(text):
    cs = compare.parse_criteria(text)
    return gr.update(choices=cs, value=cs[0] if cs else None)


def pick_case(rel):
    if not rel:
        return gr.skip(), gr.skip()
    from whatif_lab import case_dir  # noqa: PLC0415

    return Image.open(case_dir() / rel).convert("RGB"), {"from": "case", "path": rel}


def build() -> gr.Blocks:
    with gr.Blocks(title="ArchSim 실험실") as demo:
        gr.Markdown("## ArchSim 실험실\n이미지를 만들고, 판정하고, 기준 문장별로 비교하고, 모든 실행을 기록해요. "
                    f"기록 폴더: `{compare.lab_dir()}`")
        src_a, src_b = gr.State(None), gr.State(None)
        with gr.Tabs() as tabs:
            with gr.Tab("1. 이미지 만들기·판정", id="edit"):
                if os.environ.get("ARCHEXSIM_CASE_DIR"):
                    import whatif_lab  # noqa: PLC0415

                    wl = whatif_lab.build_tab()
                else:
                    wl = None
                    gr.Markdown("편집 실험실은 `ARCHEXSIM_CASE_DIR`(비공개 폴더)를 설정해야 열려요.")
            with gr.Tab("2. 표현 단위 비교", id="compare", elem_id="tab-compare"):
                with gr.Row():
                    img_a = gr.Image(type="pil", label="A (기준 건물)", height=320)
                    img_b = gr.Image(type="pil", label="B (비교 대상)", height=320)
                with gr.Row():
                    if os.environ.get("ARCHEXSIM_CASE_DIR"):
                        import whatif_lab  # noqa: PLC0415

                        choices = whatif_lab.base_choices()
                        pick_a = gr.Dropdown(choices, value=None, label="A를 비공개 폴더에서", scale=2)
                        pick_b = gr.Dropdown(choices, value=None, label="B를 비공개 폴더에서", scale=2)
                        pick_a.change(pick_case, pick_a, [img_a, src_a])
                        pick_b.change(pick_case, pick_b, [img_b, src_b])
                    swap = gr.Button("A ↔ B", size="sm", scale=1)
                img_a.upload(lambda: {"from": "upload"}, None, src_a)
                img_b.upload(lambda: {"from": "upload"}, None, src_b)
                with gr.Row():
                    with gr.Column(scale=3):
                        crit = gr.Textbox(lines=5, label="기준 문장 (한 줄에 하나, 영어 권장)",
                                          placeholder="visually separated upper and lower masses\n"
                                                      "a concrete wall wrapping a courtyard\n"
                                                      "# 으로 시작하는 줄은 무시")
                        note = gr.Textbox(label="메모 (무엇을 확인하려는 실행인지)")
                    with gr.Column(scale=2):
                        methods = gr.CheckboxGroup(method_choices(), value=compare.DEFAULT_METHODS,
                                                   label="방법 (켜고 끄면 바로 다시 계산)")
                        auto = gr.Checkbox(True, label="방법을 바꾸면 바로 다시 계산")
                with gr.Accordion("참조 이미지 (선택): B가 참조들 사이에서 A와 몇 번째로 가까운지", open=False):
                    refs = gr.File(file_count="multiple", file_types=["image"], label="참조 이미지들")
                with gr.Row():
                    go = gr.Button("이 컴퓨터에서 비교", variant="primary", scale=3)
                    runner = gr.Dropdown(RUNNERS, value="runner", label="Colab 러너", scale=1)
                    to_colab = gr.Button("Colab으로 보내기", scale=2)
                msg = gr.Markdown()
                gr.Markdown("**유사도 (raw cosine)** · 방법마다 범위가 달라요 (DIOR는 0.01 단위로 움직여요). "
                            "방법끼리는 아래 '문장 순위'로 비교하세요.")
                grid = gr.Dataframe(interactive=False, wrap=True)
                gr.Markdown("**이 쌍에서 문장 순위** (1 = 이 방법이 보기에 A와 B가 가장 닮은 측면)")
                grid_rank = gr.Dataframe(interactive=False, wrap=True)
                grid_b = gr.Dataframe(interactive=False, wrap=True, visible=False,
                                      label="참조 중 B 순위 (1 = B가 A와 가장 가까움)")
                with gr.Accordion("근거 (teacher 서술, 박스)", open=False):
                    evidence = gr.Markdown()
                with gr.Accordion("어디가 비슷한가: 하이라이트", open=True):
                    with gr.Row():
                        hl_crit = gr.Dropdown([], label="기준 문장", scale=3)
                        hl_mode = gr.Radio([(v, k) for k, v in explain.MODES.items()], value="attention",
                                           label="방식", scale=3)
                        hl_method = gr.Dropdown([k for k, v in compare.METHODS.items() if v[2] or k in ("dinov2", "sscd")],
                                                value="dior-q3-2b", label="방법 (가려 보기용; attention은 DIOR)", scale=2)
                    with gr.Row():
                        hl_layers = gr.Radio([(v, k) for k, v in explain.LAYERS.items()], value="late", label="층 (점검 결과 뒤쪽이 가장 정확)")
                        hl_query = gr.Radio([(v, k) for k, v in explain.QUERIES.items()], value="last", label="질의 토큰")
                        hl_contrast = gr.Checkbox(True, label=f"중립 문장(\"{explain.NEUTRAL}\") 대비 더해진 attention만")
                        hl_grid = gr.Slider(2, 8, value=4, step=1, label="가려 보기 격자")
                        hl_sign = gr.Radio([("닮게 만드는 부분", "similar"), ("다르게 만드는 부분", "different")],
                                           value="similar", label="가려 보기: 무엇을 표시")
                    with gr.Row():
                        hl_go = gr.Button("하이라이트", variant="primary", scale=3)
                        hl_mask = gr.Image(type="pil", label="편집 영역 마스크 (선택, 흰색 = 편집)", height=120, scale=1)
                    with gr.Row():
                        hl_a = gr.Image(type="pil", label="A 하이라이트", interactive=False)
                        hl_b = gr.Image(type="pil", label="B 하이라이트", interactive=False)
                    hl_msg = gr.Markdown()
                    gr.Markdown(explain.CAVEAT)
            with gr.Tab("3. 실험 기록", id="runs"):
                with gr.Row():
                    collect_btn = gr.Button("Colab 결과 가져오기", scale=1)
                    refresh = gr.Button("새로고침", scale=1)
                    run_dd = gr.Dropdown(run_choices(), value=None, label="실행 다시 열기 (비교 탭에 채워져요)", scale=4)
                collect_msg = gr.Markdown()
                runs = gr.Dataframe(compare.runs_table(compare.read_runs()), headers=compare.RUNS_HEADERS,
                                    interactive=False, wrap=True)

        ins = [img_a, img_b, crit, methods, refs, note, src_a, src_b]
        outs = [grid, grid_rank, grid_b, evidence, msg, runs, run_dd]
        go.click(run_compare, ins, outs)
        methods.input(maybe_rerun, [auto, *ins], outs)
        to_colab.click(send_colab, [*ins, runner], msg)
        crit.change(crit_options, crit, hl_crit)
        hl_in = [img_a, img_b, hl_crit, hl_mode, hl_method, hl_layers, hl_query, hl_contrast, hl_grid, hl_sign, hl_mask,
                 src_a, src_b]
        hl_go.click(run_explain, hl_in, [hl_a, hl_b, hl_msg])
        for c in (hl_layers, hl_query, hl_contrast, hl_crit):  # cached forward passes: switching is instant
            c.input(lambda *x: run_explain(*x) if x[0] is not None and x[1] is not None and x[2] else
                    (gr.skip(), gr.skip(), gr.skip()), hl_in, [hl_a, hl_b, hl_msg])
        swap.click(lambda a, b, sa, sb: (b, a, sb, sa), [img_a, img_b, src_a, src_b], [img_a, img_b, src_a, src_b])
        collect_btn.click(collect_colab, None, [collect_msg, runs, run_dd])
        refresh.click(lambda: (gr.update(value=compare.runs_table(compare.read_runs())),
                               gr.update(choices=run_choices())), None, [runs, run_dd])
        run_dd.input(load_run, run_dd, [img_a, img_b, grid, grid_rank, grid_b, evidence, msg, crit, methods, note]
                     ).then(lambda: gr.Tabs(selected="compare"), None, tabs)
        if wl:
            wl["to_compare"].click(from_whatif, [wl["base"], wl["base_rel"], wl["sel"], wl["condition"], wl["feature"]],
                                   [img_a, img_b, crit, src_a, src_b, tabs])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7862)
    p.add_argument("--share", action="store_true", help="public link; refused while a case folder is set")
    args = p.parse_args()
    if args.share and os.environ.get("ARCHEXSIM_CASE_DIR"):
        sys.exit("--share is not allowed while ARCHEXSIM_CASE_DIR (private case photos) is set")
    allowed = [str(compare.lab_dir())] + ([os.environ["ARCHEXSIM_CASE_DIR"]] if os.environ.get("ARCHEXSIM_CASE_DIR") else [])
    build().launch(server_name="127.0.0.1", server_port=args.port, share=args.share, allowed_paths=allowed)


if __name__ == "__main__":
    main()
