"""Score the PoC pairs with the baselines and write the report.

    python -m archexsim.poc.run --data-dir <DATA_DIR> --out <RUN_DIR> \
        [--methods clip,siglip2,...] [--levels L0,L1,L2,L3] [--case-dir <private dir>]

Writes to ``<RUN_DIR>``: scores.csv, comparisons.csv, summary.csv, per_aspect.csv,
level_gap.csv, qc_table.csv, report.md, env.txt (pip freeze + GPU), and, with
--case-dir, case_probe.csv. Image ids in scores.csv are anchor ids and pair ids,
never file contents, so the folder can be shared without images.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..anchors import AnchorStore
from ..pairs import PairStore
from . import LEVELS
from .build import ItemStore, poc_paths, qc_verdict
from .embedders import ALL_METHODS, Method, build_methods
from .evaluate import comparisons, level_gap, summarize
from .spec import SpecStore


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def write_env(out: Path) -> None:
    lines = [f"python {sys.version}", f"platform {platform.platform()}"]
    try:
        import torch

        lines.append(f"torch {torch.__version__} cuda={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"gpu {torch.cuda.get_device_name(0)}")
    except ImportError:
        pass
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (out / "env.txt").write_text("\n".join(lines) + "\n\n" + freeze.stdout, encoding="utf-8")


def load_overrides(path: Path) -> dict[tuple[str, str, str], str]:
    """Optional manual QC verdicts: CSV anchor_id,editor,aspect,verdict(pass|fail)."""
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {(r.anchor_id, r.editor, r.aspect): r.verdict for r in df.itertuples()}


def collect(data_dir: Path, include_unchecked: bool):
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    specs_path, items_path = poc_paths(data_dir)
    specs = SpecStore(specs_path).all()
    items = ItemStore(items_path).all()
    recs = {r.pair_id: r for r in pstore.all()}
    overrides = load_overrides(data_dir / "poc" / "qc_overrides.csv")

    images: dict[str, Image.Image] = {}
    qc_rows, passed = [], set()
    for it in items:
        rec = recs[it.pair_id]
        verdict = overrides.get((it.anchor_id, it.editor, it.aspect)) or qc_verdict(rec.qc, it.aspect)
        judges = rec.qc.get("judges")
        changed = []
        for j in (judges.values() if isinstance(judges, dict) else []):
            if isinstance(j, dict):
                changed += j.get("changed_aspects", []) or []
        qc_rows.append(dict(anchor_id=it.anchor_id, editor=it.editor, aspect=it.aspect,
                            pair_id=it.pair_id, verdict=verdict,
                            lpips_full=rec.qc.get("lpips_full"),
                            changed_aspects=";".join(sorted(set(changed))),
                            usage_restriction=rec.usage_restriction))
        if verdict == "pass" or (verdict == "unchecked" and include_unchecked):
            passed.add((it.anchor_id, it.editor, it.aspect))
        images[it.pair_id] = pstore.load(rec.edited_path)
        a_key = f"A:{it.anchor_id}"
        if a_key not in images:
            images[a_key] = astore.load_image(astore.get(it.anchor_id))
    return specs, items, images, pd.DataFrame(qc_rows), passed


def plan(specs, items, levels):
    """Which (image, condition) each method needs, and the score rows to fill."""
    conds: dict[str, str] = {}
    rows = []
    by_anchor_editor: dict[tuple[str, str], dict[str, str]] = {}
    for it in items:
        by_anchor_editor.setdefault((it.anchor_id, it.editor), {})[it.aspect] = it.pair_id
    for (anchor, editor), edits in by_anchor_editor.items():
        for lv in levels:
            for k in edits:
                if k == "null" or f"{anchor}__{k}" not in specs:
                    continue
                cid = f"{anchor}|{k}|{lv}"
                conds[cid] = specs[f"{anchor}__{k}"].conditions[lv]
                for other, pid in edits.items():
                    rows.append(dict(editor=editor, level=lv, anchor_id=anchor, cond_aspect=k,
                                     other=other, a=f"A:{anchor}", b=pid, cond=cid))
    return conds, pd.DataFrame(rows)


def score_all(methods: list[Method], images, conds, todo: pd.DataFrame) -> pd.DataFrame:
    out = []
    needed = set(zip(todo.a, todo.cond)) | set(zip(todo.b, todo.cond))
    for m in methods:
        t0 = time.time()
        m.set_inputs(images, conds)
        m.prepare(needed)
        df = todo.copy()
        df["method"] = m.name
        df["uses_condition"] = m.uses_condition
        df["score"] = [m.sim(a, b, c) for a, b, c in zip(df.a, df.b, df.cond)]
        out.append(df)
        print(f"[run] {m.name}: {len(df)} scores in {time.time() - t0:.0f}s")
        m.unload()
    return pd.concat(out, ignore_index=True)


def load_case_image(case_dir: Path, spec: dict, key: str = "") -> Image.Image:
    if "url" in spec:  # downloaded (and cropped) by archexsim.poc.case_images
        from .case_images import public_path

        return Image.open(public_path(case_dir, key)).convert("RGB")
    ims = [Image.open(case_dir / f).convert("RGB") for f in spec["files"]]
    if len(ims) == 1:
        return ims[0]
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims)), "white")
    y = 0
    for i in ims:
        canvas.paste(i, (0, y))
        y += i.height
    return canvas


def case_probe(methods: list[Method], case_dir: Path, probe_file: Path) -> pd.DataFrame:
    cfg = json.loads(probe_file.read_text(encoding="utf-8"))
    probes = [p for p in cfg["probes"] if p.get("enabled", True)]
    keys = {p["a"] for p in probes} | {p["b"] for p in probes}
    images, missing = {}, []
    for k in sorted(keys):
        try:
            images[k] = load_case_image(case_dir, cfg["images"][k], k)
        except FileNotFoundError:
            missing.append(k)
    if missing:
        print(f"[case] missing images {missing}: run archexsim.poc.case_images first; "
              "probes that need them are skipped")
    probes = [p for p in probes if p["a"] in images and p["b"] in images]
    cfg = {**cfg, "probes": probes}
    conds = {p["id"] + "|" + p["a"]: p["condition"] for p in probes}
    rows = []
    for m in methods:
        m.set_inputs(images, conds)
        needed = set()
        for p in cfg["probes"]:
            cid = p["id"] + "|" + p["a"]
            needed |= {(p["a"], cid), (p["b"], cid)}
        m.prepare(needed)
        for p in cfg["probes"]:
            cid = p["id"] + "|" + p["a"]
            rows.append(dict(method=m.name, case=p["case"], a=p["a"], b=p["b"], id=p["id"],
                             condition=p["condition"], court=p["court"],
                             protection=p.get("protection", ""), level=p.get("level", ""),
                             score=m.sim(p["a"], p["b"], cid)))
        m.unload()
    df = pd.DataFrame(rows)
    # rank of each condition within the same image pair (1 = most similar), per method
    df["rank_in_pair"] = df.groupby(["method", "a", "b"])["score"].rank(ascending=False)
    return df


def report(out: Path, qc: pd.DataFrame, summary: pd.DataFrame, gap: pd.DataFrame,
           per_aspect: pd.DataFrame, case: pd.DataFrame | None) -> str:
    def md(df: pd.DataFrame) -> str:
        if not len(df):
            return "(no rows)"
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        head = "| " + " | ".join(map(str, df.columns)) + " |"
        sep = "| " + " | ".join("---" for _ in df.columns) + " |"
        body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join([head, sep, *body])

    lines = ["# ArchSim mini PoC report", "",
             "Metrics: share of comparisons in the expected order (0.5 = chance for "
             "condition_swap; condition-blind methods score exactly 0.5 there). "
             "95% CI = bootstrap over anchors.", ""]
    q = qc.groupby(["editor", "aspect", "verdict"]).size().unstack(fill_value=0).reset_index()
    lines += ["## Edit QC (per editor x aspect)", "", md(q), ""]
    ent = Counter()
    for r in qc.itertuples():
        for a in filter(None, r.changed_aspects.split(";")):
            if a != r.aspect:
                ent[(r.editor, r.aspect, a)] += 1
    if ent:
        e = pd.DataFrame([(*k, v) for k, v in ent.items()],
                         columns=["editor", "edited_aspect", "also_changed", "n"])
        lines += ["### Unintended aspect changes reported by judges", "",
                  md(e.sort_values("n", ascending=False)), ""]
    for met in ("condition_swap", "aspect_sensitivity", "null_check"):
        s = summary[summary.metric == met]
        if len(s):
            piv = s.assign(cell=s.apply(lambda r: f"{r['mean']:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]",
                                        axis=1))
            piv = piv.pivot_table(index=["method", "editor"], columns="level", values="cell",
                                  aggfunc="first").reset_index()
            lines += [f"## {met}", "", md(piv), ""]
    lines += ["## Level gap (L3 minus L1, paired over anchors)", "", md(gap), ""]
    pa = per_aspect[per_aspect.level == "L3"] if "level" in per_aspect else per_aspect
    if len(pa):
        piv = pa.pivot_table(index=["method", "metric"], columns="aspect", values="mean").reset_index()
        lines += ["## Per aspect at L3 (all editors)", "", md(piv), ""]
    if case is not None and len(case):
        lines += ["## Case-law probe (qualitative; rank 1 = most similar condition for that pair)",
                  "", md(case[[c for c in ["method", "id", "condition", "protection", "court", "score",
                                   "rank_in_pair"] if c in case]]), ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", default=",".join(ALL_METHODS))
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--strict-qc", action="store_true",
                    help="drop items without a QC verdict (default keeps 'unchecked')")
    ap.add_argument("--case-dir", type=Path, help="private folder with case-law images")
    ap.add_argument("--case-probe", type=Path, default=Path("poc/case_probe.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    seed_everything(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    write_env(a.out)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))

    specs, items, images, qc, passed = collect(a.data_dir, include_unchecked=not a.strict_qc)
    qc.to_csv(a.out / "qc_table.csv", index=False)
    conds, todo = plan(specs, items, a.levels.split(","))
    print(f"[run] {len(items)} items, {len(conds)} conditions, {len(todo)} score rows per method")

    methods = build_methods([m for m in a.methods.split(",") if m])
    scores = score_all(methods, images, conds, todo) if len(todo) else pd.DataFrame()
    case = None
    if a.case_dir:
        case = case_probe(build_methods([m.name for m in methods]), a.case_dir, a.case_probe)
        case.to_csv(a.out / "case_probe.csv", index=False)
    if scores.empty:
        print("[run] no PoC pairs yet: writing a report with the case-law probe only")
        empty = pd.DataFrame(columns=["method", "editor", "level", "metric", "aspect", "mean",
                                      "ci_lo", "ci_hi", "n"])
        report(a.out, qc if len(qc) else pd.DataFrame(columns=["editor", "aspect", "verdict",
                                                               "changed_aspects"]),
               empty, pd.DataFrame(), empty, case)
        print(f"[run] report -> {a.out / 'report.md'}")
        return
    scores.drop(columns=["a", "b"]).to_csv(a.out / "scores.csv", index=False)
    comp = comparisons(scores, passed)
    comp.to_csv(a.out / "comparisons.csv", index=False)
    summary = summarize(comp, n_boot=a.n_boot, seed=a.seed)
    summary.to_csv(a.out / "summary.csv", index=False)
    per_aspect = summarize(comp, by=("method", "level", "metric", "aspect"), n_boot=a.n_boot,
                           seed=a.seed)
    per_aspect.to_csv(a.out / "per_aspect.csv", index=False)
    gap = level_gap(comp, n_boot=a.n_boot, seed=a.seed)
    gap.to_csv(a.out / "level_gap.csv", index=False)
    report(a.out, qc, summary, gap, per_aspect, case)
    print(f"[run] report -> {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
