"""What-if edits on adjudicated building pairs (protocol trial, qualitative).

For a case pair (A = plaintiff exterior, B = defendant exterior) we edit B and ask whether a
method's *conditioned* score moves only for the feature the court pointed at:

- ``removal``: take away from B a feature the court found similar -> that probe's score drops.
- ``transplant``: give B the plaintiff's version of a feature the court found different ->
  that probe's score rises.
- ``irrelevant`` (weather, light) and ``null``: scores barely move.

Edits are listed in ``poc/case_whatif.json``; each one cites the court statement it tests.
Results answer only "does the score respond to the feature the court named"; they are never an
infringement finding. Input and edited images stay in the private case folder
(``<case_dir>/whatif/``): never in the repo, the share bundle or a paper figure.

    python -m archexsim.poc.case_whatif draft --case-dir <private>          # spec MLLM fits each instruction to the image
    python -m archexsim.poc.case_whatif edit  --case-dir <private> --editors flux-or,nanobanana
    python -m archexsim.poc.case_whatif qc    --case-dir <private>
    python -m archexsim.poc.case_whatif score --case-dir <private> --out <RUN_DIR> [--methods ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..aspects import KEEP_REST
from .build import EDITOR_ALIASES, qc_verdict, stable_seed

KINDS = ("removal", "transplant", "irrelevant", "null")
EXPECT = {"removal": "down", "transplant": "up", "irrelevant": "flat", "null": "flat"}


@dataclass
class WhatIfItem:
    edit_id: str
    editor: str
    base: str
    path: str  # relative to <case_dir>/whatif
    sha256: str
    model_id: str
    seed: int | None
    usage_restriction: str
    instruction: str
    created: str
    qc: dict = field(default_factory=dict)


def whatif_dir(case_dir: Path) -> Path:
    return Path(case_dir) / "whatif"


class WhatIfStore:
    """Append-only jsonl in the private folder; the latest line per (edit, editor) wins."""

    def __init__(self, case_dir: Path):
        self.dir = whatif_dir(case_dir)
        self.path = self.dir / "items.jsonl"

    def all(self) -> list[WhatIfItem]:
        if not self.path.exists():
            return []
        latest = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                latest[(d["edit_id"], d["editor"])] = WhatIfItem(**d)
        return list(latest.values())

    def append(self, item: WhatIfItem) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    def load(self, item: WhatIfItem) -> Image.Image:
        return Image.open(self.dir / item.path).convert("RGB")


def load_config(path: Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for e in cfg["edits"]:
        if e["kind"] not in KINDS:
            raise ValueError(f"{e['id']}: unknown kind {e['kind']}")
        e.setdefault("expect", EXPECT[e["kind"]])
    return cfg


def full_instruction(edit: dict) -> str:
    text = edit["instruction"].strip()
    if edit["kind"] == "null":
        return text
    # irrelevant edits change light/weather on purpose, so they only keep the building
    if edit["kind"] == "irrelevant":
        return text + " Keep the building, the camera viewpoint and the framing identical."
    return text + KEEP_REST


DRAFT_PROMPT = """You prepare one controlled edit of a building exterior photo for a research test.
The edit must change exactly one feature of the building in the image and nothing else.

Feature the edit is about (from a court decision, for context only): {court}
Draft edit instruction: "{instruction}"

Look at the image. Rewrite the instruction so an image-editing model can carry it out on THIS
photo: name the building part by where it is in the image (left/right/top, which volume), keep it
one or two sentences, describe only the change. Do not judge similarity or legality.
Answer only with JSON:
{{"instruction": "...", "target_visible": true/false, "feasible": true/false, "why_not": "..."}}"""


def spec_model() -> str:
    return os.environ.get("ARCHEXSIM_SPEC_MODEL", "").strip()


class DraftStore:
    """``<case_dir>/whatif/specs.jsonl``: the spec model's version of each instruction."""

    def __init__(self, case_dir: Path):
        self.path = whatif_dir(case_dir) / "specs.jsonl"

    def all(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        out = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                out[d["edit_id"]] = d
        return out

    def append(self, d: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def parse_draft(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in spec model answer: {text[:200]!r}")
    d = json.loads(m.group(0))
    return {"instruction": str(d.get("instruction", "")).strip(),
            "target_visible": bool(d.get("target_visible", True)),
            "feasible": bool(d.get("feasible", True)), "why_not": str(d.get("why_not", ""))}


def ask_spec_model(model: str, image: Image.Image, edit: dict, timeout: int = 180) -> dict:
    import requests

    from ..imageutils import to_data_url
    from .spec import CHAT_URL

    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (use Colab Secrets).")
    content = [{"type": "text", "text": DRAFT_PROMPT.format(court=edit["court"],
                                                            instruction=edit["instruction"])},
               {"type": "image_url", "image_url": {"url": to_data_url(image, "JPEG")}}]
    r = requests.post(CHAT_URL, headers={"Authorization": f"Bearer {key}",
                                         "X-Title": "ArchExSim what-if specs"},
                      json={"model": model, "messages": [{"role": "user", "content": content}],
                            "temperature": 0}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:300]}")
    return parse_draft(r.json()["choices"][0]["message"]["content"] or "")


def cmd_draft(case_dir: Path, cfg: dict, probe_cfg: dict, model: str, redo: bool = False,
              asker=ask_spec_model) -> None:
    store = DraftStore(case_dir)
    have = store.all()
    edits = [e for e in cfg["edits"] if e["kind"] != "null" and (redo or e["id"] not in have)]
    bases = _base_images(case_dir, probe_cfg, {e["base"] for e in edits})
    for e in edits:
        if e["base"] not in bases:
            continue
        try:
            d = asker(model, bases[e["base"]], e)
        except Exception as ex:  # keep going
            print(f"[whatif-draft] {e['id']}: {ex}")
            continue
        store.append({"edit_id": e["id"], "drafted_by": model, "original": e["instruction"], **d})
        flag = "" if d["feasible"] and d["target_visible"] else f"  !! not feasible: {d['why_not']}"
        print(f"[whatif-draft] {e['id']}: {d['instruction']}{flag}")


def resolve_instruction(edit: dict, drafts: dict[str, dict]) -> tuple[str, str]:
    """(instruction to send, who wrote it). The spec model's version wins when it exists."""
    d = drafts.get(edit["id"])
    if d and d.get("instruction"):
        return full_instruction({**edit, "instruction": d["instruction"]}), d["drafted_by"]
    return full_instruction(edit), "config"


def _base_images(case_dir: Path, probe_cfg: dict, keys: set[str]) -> dict[str, Image.Image]:
    from .run import load_case_image

    out = {}
    for k in sorted(keys):
        try:
            out[k] = load_case_image(Path(case_dir), probe_cfg["images"][k], k)
        except FileNotFoundError:
            print(f"[whatif] image {k} missing: run archexsim.poc.case_images first")
    return out


def cmd_edit(case_dir: Path, cfg: dict, probe_cfg: dict, editors: list[str],
             only: list[str] | None = None, require_draft: bool = True) -> None:
    from ..editors import get_editor

    store = WhatIfStore(case_dir)
    drafts = DraftStore(case_dir).all()
    done = {(i.edit_id, i.editor) for i in store.all()}
    edits = [e for e in cfg["edits"] if not only or e["id"] in only]
    bases = _base_images(case_dir, probe_cfg, {e["base"] for e in edits})
    for ed in editors:
        editor = get_editor(EDITOR_ALIASES[ed])
        for e in edits:
            if (e["id"], ed) in done or e["base"] not in bases:
                continue
            d = drafts.get(e["id"])
            if e["kind"] != "null":
                if d is None and require_draft:
                    print(f"[whatif] skip {e['id']}: no spec-model draft (run the draft step)")
                    continue
                if d is not None and not (d["feasible"] and d["target_visible"]):
                    print(f"[whatif] skip {e['id']}: spec model says not feasible: {d['why_not']}")
                    continue
            seed = stable_seed("whatif", e["id"], ed)
            instr, _ = resolve_instruction(e, drafts)
            try:
                res = editor.edit(bases[e["base"]], instr, seed=seed)
            except Exception as ex:  # keep going; report at the end
                print(f"[whatif] {e['id']}/{ed}: {ex}")
                continue
            name = f"{e['id']}__{ed}.png"
            store.dir.mkdir(parents=True, exist_ok=True)
            res.image.convert("RGB").save(store.dir / name)
            sha = hashlib.sha256((store.dir / name).read_bytes()).hexdigest()
            store.append(WhatIfItem(
                edit_id=e["id"], editor=ed, base=e["base"], path=name, sha256=sha,
                model_id=res.model_id, seed=res.seed, usage_restriction=res.usage_restriction,
                instruction=instr, created=datetime.now(timezone.utc).isoformat(timespec="seconds")))
            print(f"[whatif] {e['id']}/{ed} -> {name} ({res.usage_restriction})")


def cmd_qc(case_dir: Path, cfg: dict, probe_cfg: dict, redo: bool = False) -> None:
    from ..qc import run_qc

    store = WhatIfStore(case_dir)
    edits = {e["id"]: e for e in cfg["edits"]}
    items = store.all()
    bases = _base_images(case_dir, probe_cfg, {i.base for i in items})
    for it in items:
        if (it.qc and not redo) or it.base not in bases or it.edit_id not in edits:
            continue
        e = edits[it.edit_id]
        it.qc = run_qc(bases[it.base], store.load(it), e["aspect"], it.instruction)
        store.append(it)
        print(f"[whatif-qc] {it.edit_id}/{it.editor}: {qc_verdict(it.qc, e['aspect'])}")


def _row(images: list[tuple[str, Image.Image, str]], height: int) -> Image.Image:
    """One labelled strip: [(label, image, qc color or '')]."""
    from PIL import ImageDraw

    ims = [(t, im.resize((max(1, round(im.width * height / im.height)), height)), c)
           for t, im, c in images]
    sheet = Image.new("RGB", (sum(i.width + 4 for _, i, _ in ims), height + 30), "white")
    d, x = ImageDraw.Draw(sheet), 0
    for t, im, c in ims:
        sheet.paste(im, (x, 30))
        if c:
            d.rectangle((x, 2, x + 10, 12), fill=c)
        d.text((x + (14 if c else 2), 2), t[:60], fill="black")
        x += im.width + 4
    return sheet


def case_sheets(case_dir: Path, cfg: dict | None, probe_cfg: dict, height: int = 256,
                quality: int = 80) -> dict[str, bytes]:
    """Small JPEG sheets for checking by eye (INTERNAL USE ONLY, never published):
    one per case pair (A | B, to check crops and figure mapping) and, with ``cfg``, one per
    edited image (A | B | null edit | each edit, with its QC colour)."""
    import io

    probes = [p for p in probe_cfg["probes"] if p.get("enabled", True)]
    pairs = sorted({(p["case"], p["a"], p["b"]) for p in probes})
    images = _base_images(case_dir, probe_cfg, {k for _, a, b in pairs for k in (a, b)})
    out = {}

    def jpg(im):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    for case, a, b in pairs:
        if a in images and b in images:
            out[f"pair_{a}__{b}"] = jpg(_row([(f"A {a}", images[a], ""),
                                              (f"B {b}", images[b], "")], height))
    if cfg is not None:
        store = WhatIfStore(case_dir)
        edits = {e["id"]: e for e in cfg["edits"]}
        items = [i for i in store.all() if i.edit_id in edits]
        color = {"pass": "green", "fail": "red"}
        for base in sorted({i.base for i in items}):
            if base not in images:
                continue
            refs = sorted({p["a"] for p in probes if p["b"] == base and p["a"] in images})
            for ed in sorted({i.editor for i in items if i.base == base}):
                row = [(f"A {r}", images[r], "") for r in refs] + [(f"B {base}", images[base], "")]
                mine = sorted((i for i in items if i.base == base and i.editor == ed),
                              key=lambda i: (edits[i.edit_id]["kind"] != "null", i.edit_id))
                for i in mine:
                    v = qc_verdict(i.qc, edits[i.edit_id]["aspect"]) if i.qc else "unchecked"
                    row.append((f"{i.edit_id} {v}", store.load(i), color.get(v, "gray")))
                out[f"whatif_{base}__{ed}"] = jpg(_row(row, height))
    return out


def score(methods, case_dir: Path, cfg: dict, probe_cfg: dict,
          include_failed_qc: bool = True) -> pd.DataFrame:
    """One row per (method, edit, editor, probe): score before (A,B) and after (A,B')."""
    store = WhatIfStore(case_dir)
    edits = {e["id"]: e for e in cfg["edits"]}
    items = [i for i in store.all() if i.edit_id in edits]
    probes = [p for p in probe_cfg["probes"] if p.get("enabled", True)]
    keys = {i.base for i in items} | {p["a"] for p in probes if p["b"] in {i.base for i in items}}
    images = _base_images(case_dir, probe_cfg, keys)
    tasks = []  # (item, probe)
    for it in items:
        verdict = qc_verdict(it.qc, edits[it.edit_id]["aspect"]) if it.qc else "unchecked"
        if verdict == "fail" and not include_failed_qc:
            continue
        images[f"W:{it.edit_id}:{it.editor}"] = store.load(it)
        for p in probes:
            if p["b"] == it.base and p["a"] in images:
                tasks.append((it, p, verdict))
    # Baseline for an edit = the SAME editor's null edit of the same image when it exists: a
    # regenerated "unchanged" image already moves scores (resampling, color shifts), and that
    # drift must not be credited to the edit. Null edits themselves are compared to the original.
    null_of = {(it.base, it.editor): f"W:{it.edit_id}:{it.editor}" for it in items
               if edits[it.edit_id]["kind"] == "null" and f"W:{it.edit_id}:{it.editor}" in images}

    def baseline(it, p):
        if edits[it.edit_id]["kind"] != "null" and (it.base, it.editor) in null_of:
            return null_of[(it.base, it.editor)], "null_edit"
        return p["b"], "original"

    conds = {p["id"] + "|" + p["a"]: p["condition"] for _, p, _ in tasks}
    rows = []
    for m in methods:
        m.set_inputs(images, conds)
        needed = set()
        for it, p, _ in tasks:
            cid = p["id"] + "|" + p["a"]
            needed |= {(p["a"], cid), (p["b"], cid), (f"W:{it.edit_id}:{it.editor}", cid),
                       (baseline(it, p)[0], cid)}
        m.prepare(needed)
        for it, p, verdict in tasks:
            e, cid = edits[it.edit_id], p["id"] + "|" + p["a"]
            base_img, base_kind = baseline(it, p)
            before = m.sim(p["a"], base_img, cid)
            before_original = m.sim(p["a"], p["b"], cid)
            after = m.sim(p["a"], f"W:{it.edit_id}:{it.editor}", cid)
            rows.append(dict(method=m.name, uses_condition=m.uses_condition, case=e["case"],
                             edit_id=e["id"], kind=e["kind"], editor=it.editor, qc=verdict,
                             usage_restriction=it.usage_restriction, a=p["a"], probe=p["id"],
                             condition=p["condition"], court=p["court"],
                             is_target=p["id"] in e.get("target_probes", []), expect=e["expect"],
                             baseline=base_kind, before_original=before_original,
                             before=before, after=after, delta=after - before))
        m.unload()
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (method, edit, editor).

    - target_delta: mean delta over the edit's target probes
    - others_median: median delta over the other probes of the same pair(s)
    - selectivity: (target_delta - others_median), sign-flipped for removals, so > 0 = the
      targeted feature moved more than the rest, in the expected direction
    - target_rank: rank of the target among all probes by delta in the expected direction
      (1 = moved most); condition-blind methods tie everything (rank = mean rank)
    - max_abs_delta: largest |delta| (for irrelevant / null edits this should be small)
    """
    out = []
    for (m, eid, ed), g in df.groupby(["method", "edit_id", "editor"], sort=False):
        kind, expect = g.kind.iloc[0], g.expect.iloc[0]
        if "a" in g and g.is_target.any():
            # compare only within the same reference image A as the target: probes against a
            # different plaintiff work (e.g. Shine '99 vs Olympic Tower) are another pair
            g = g[g.a.isin(set(g[g.is_target].a))]
        row = dict(method=m, edit_id=eid, editor=ed, kind=kind, expect=expect, qc=g.qc.iloc[0],
                   n_probes=len(g), max_abs_delta=float(g.delta.abs().max()))
        tg, ot = g[g.is_target], g[~g.is_target]
        if len(tg) and expect in ("up", "down"):
            sign = 1.0 if expect == "up" else -1.0
            row["target_delta"] = float(tg.delta.mean())
            row["others_median"] = float(ot.delta.median()) if len(ot) else np.nan
            row["selectivity"] = sign * (row["target_delta"] - (row["others_median"]
                                                                if len(ot) else 0.0))
            r = (sign * g.delta).rank(ascending=False, method="average")
            row["target_rank"] = float(r[g.is_target].mean())
            row["hit"] = bool(row["selectivity"] > 1e-6)
        out.append(row)
    return pd.DataFrame(out)


def report(out: Path, df: pd.DataFrame, summ: pd.DataFrame, cfg: dict) -> str:
    def md(d: pd.DataFrame) -> str:
        if not len(d):
            return "(no rows)"
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
        head = "| " + " | ".join(map(str, d.columns)) + " |"
        sep = "| " + " | ".join("---" for _ in d.columns) + " |"
        body = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
        return "\n".join([head, sep, *body])

    lines = ["# What-if edits on adjudicated pairs (protocol trial)", "",
             "Qualitative check, not an infringement finding: does the conditioned score respond "
             "to the feature the court pointed at? selectivity > 0 = the target moved more than "
             "the other conditions, in the expected direction. Condition-blind methods give "
             "selectivity 0 by construction. delta is measured against the same editor's null "
             "edit when there is one (column baseline), so regeneration drift is not counted; "
             "the null-edit rows themselves show that drift against the original image.", ""]
    if len(summ):
        tgt = summ[summ.kind.isin(["removal", "transplant"])]
        if len(tgt):
            lines += ["## Removal / transplant", "",
                      md(tgt[["method", "edit_id", "editor", "kind", "qc", "target_delta",
                              "others_median", "selectivity", "target_rank", "n_probes"]]), ""]
            hit = tgt.groupby("method").agg(hit_rate=("hit", "mean"), n=("hit", "size"),
                                            mean_selectivity=("selectivity", "mean")).reset_index()
            lines += ["### Per method", "", md(hit), ""]
        ok = summ[summ.qc == "pass"]
        t_ok = ok[ok.kind.isin(["removal", "transplant"])]
        c_ok = ok[ok.kind == "irrelevant"]
        if len(t_ok):
            mag = t_ok.groupby("method").agg(
                n_target=("target_delta", "size"),
                mean_selectivity=("selectivity", "mean"),
                hit_rate=("hit", "mean"),
                mean_abs_target_delta=("target_delta", lambda x: x.abs().mean())).reset_index()
            if len(c_ok):
                c = c_ok.groupby("method").max_abs_delta.agg(
                    n_control="size", mean_control_max_abs_delta="mean").reset_index()
                mag = mag.merge(c, on="method", how="left")
                mag["target_over_control"] = (mag.mean_abs_target_delta
                                              / mag.mean_control_max_abs_delta)
            lines += ["### QC-passed edits only: targeted response vs irrelevant-edit drift", "",
                      "target_over_control < 1 means a weather/light change moves the score more "
                      "than removing or transplanting the feature the court pointed at.", "",
                      md(mag), ""]
        ctl = summ[summ.kind.isin(["irrelevant", "null"])]
        if len(ctl):
            lines += ["## Controls (irrelevant / null): largest |delta|", "",
                      md(ctl[["method", "edit_id", "editor", "kind", "qc", "max_abs_delta"]]), ""]
    lines += ["## Edits and the court statement each one tests", "",
              md(pd.DataFrame([{"id": e["id"], "kind": e["kind"],
                                "targets": ",".join(e.get("target_probes", [])),
                                "court": e["court"]} for e in cfg["edits"]])), ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["draft", "edit", "qc", "score"])
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("poc/case_whatif.json"))
    ap.add_argument("--editors", default="flux", help="comma list of: " + ",".join(EDITOR_ALIASES))
    ap.add_argument("--only", default="", help="comma list of edit ids")
    ap.add_argument("--methods", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--drop-failed-qc", action="store_true")
    ap.add_argument("--model", default=spec_model(),
                    help="spec model (OpenRouter id) for the draft step, or env ARCHEXSIM_SPEC_MODEL")
    ap.add_argument("--no-draft-needed", action="store_true",
                    help="edit with the config instructions when no spec-model draft exists")
    a = ap.parse_args()
    cfg = load_config(a.config)
    probe_cfg = json.loads(Path(cfg.get("probe_file", "poc/case_probe.json")).read_text("utf-8"))
    if a.step == "draft":
        if not a.model:
            raise SystemExit("set --model or ARCHEXSIM_SPEC_MODEL (an OpenRouter vision model id)")
        cmd_draft(a.case_dir, cfg, probe_cfg, a.model, redo=a.redo)
    elif a.step == "edit":
        eds = [e.strip() for e in a.editors.split(",") if e.strip()]
        unknown = set(eds) - set(EDITOR_ALIASES)
        if unknown:
            raise SystemExit(f"unknown editors {unknown}; choose from {list(EDITOR_ALIASES)}")
        cmd_edit(a.case_dir, cfg, probe_cfg, eds, [x for x in a.only.split(",") if x] or None,
                 require_draft=not a.no_draft_needed)
    elif a.step == "qc":
        from ..qc import judge_models

        if len(set(judge_models())) < 2:
            raise SystemExit("set ARCHEXSIM_QC_JUDGES to two different vision MLLMs (OpenRouter ids)")
        cmd_qc(a.case_dir, cfg, probe_cfg, redo=a.redo)
    else:
        from .embedders import ALL_METHODS, build_methods
        from .run import seed_everything, write_env

        if not a.out:
            raise SystemExit("--out is required for score")
        seed_everything(0)
        a.out.mkdir(parents=True, exist_ok=True)
        write_env(a.out)
        methods = build_methods([m for m in (a.methods or ",".join(ALL_METHODS)).split(",") if m])
        df = score(methods, a.case_dir, cfg, probe_cfg, include_failed_qc=not a.drop_failed_qc)
        if df.empty:
            raise SystemExit("no what-if edits to score: run the edit step first")
        df.to_csv(a.out / "whatif_scores.csv", index=False)
        drafts = DraftStore(a.case_dir).all()
        pd.DataFrame([{"edit_id": e["id"], "kind": e["kind"], "court": e["court"],
                       "config_instruction": e["instruction"],
                       "sent_instruction": resolve_instruction(e, drafts)[0],
                       "drafted_by": resolve_instruction(e, drafts)[1],
                       **{k: drafts.get(e["id"], {}).get(k, "") for k in
                          ("feasible", "target_visible", "why_not")}}
                      for e in cfg["edits"]]).to_csv(a.out / "whatif_specs.csv", index=False)
        items = WhatIfStore(a.case_dir).all()
        pd.DataFrame([{"edit_id": i.edit_id, "editor": i.editor, "model_id": i.model_id,
                       "seed": i.seed, "usage_restriction": i.usage_restriction,
                       "qc": qc_verdict(i.qc, next(e["aspect"] for e in cfg["edits"]
                                                   if e["id"] == i.edit_id)) if i.qc else "unchecked",
                       "judges": json.dumps(i.qc.get("judges", {}), ensure_ascii=False)}
                      for i in items if any(e["id"] == i.edit_id for e in cfg["edits"])]
                     ).to_csv(a.out / "whatif_items.csv", index=False)
        summ = summarize(df)
        summ.to_csv(a.out / "whatif_summary.csv", index=False)
        report(a.out, df, summ, cfg)
        print(f"[whatif] report -> {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
