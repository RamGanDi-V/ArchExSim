"""Build the PoC pairs: for each anchor, 5 single-aspect edits + 1 null edit, per editor.

Steps (each can be re-run; finished items are skipped):

1. ``draft``  - MLLM drafts specs (edit instruction + L0-L3 conditions) -> specs.jsonl
2. (person)   - review specs: fix sentences, mark infeasible ones (SpecStore.review)
3. ``edit``   - run every reviewed spec + null edit with each editor -> pairs.jsonl + poc_items.jsonl
4. ``qc``     - MLLM judges + LPIPS on each item -> pairs.jsonl (qc field)

Seeds are derived from (anchor, aspect, editor) so a re-run gives the same request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from ..anchors import AnchorStore
from ..editors import REGISTRY as EDITORS
from ..pairs import PairStore
from ..pipeline import make_pair
from ..qc import judge_models, run_qc
from . import POC_ASPECTS
from .spec import EditSpec, SpecStore, draft_specs, null_spec

EDITOR_ALIASES = {
    "flux": "flux2-klein-4b (Colab GPU)",
    "flux-or": "flux2-klein-4b (OpenRouter API, eval only)",
    "nanobanana": "openrouter (Nano Banana, eval only)",
    "identity": "identity (test)",
}


def stable_seed(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


@dataclass
class PocItem:
    anchor_id: str
    aspect: str  # one of POC_ASPECTS or "null"
    editor: str  # alias, e.g. "flux"
    pair_id: str
    seed: int
    spec_id: str


class ItemStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def all(self) -> list[PocItem]:
        if not self.path.exists():
            return []
        latest = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                latest[(d["anchor_id"], d["aspect"], d["editor"])] = PocItem(**d)
        return list(latest.values())

    def append(self, item: PocItem) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(item)) + "\n")


def poc_paths(data_dir: Path) -> tuple[Path, Path]:
    d = Path(data_dir) / "poc"
    return d / "specs.jsonl", d / "poc_items.jsonl"


def cmd_draft(data_dir: Path, model: str, anchors: list[str] | None = None) -> None:
    astore = AnchorStore(data_dir)
    specs_path, _ = poc_paths(data_dir)
    store = SpecStore(specs_path)
    have = {s.anchor_id for s in store.all().values()}
    for a in astore.list():
        if (anchors and a.id not in anchors) or a.id in have:
            continue
        try:
            specs = draft_specs(astore.load_image(a), a.id, model)
        except Exception as e:  # keep going; report at the end
            print(f"[draft] {a.id}: {e}")
            continue
        store.append(specs)
        bad = {s.aspect: s.problems() for s in specs if s.problems()}
        print(f"[draft] {a.id}: {len(specs)} specs" + (f", check: {bad}" if bad else ""))


def cmd_edit(data_dir: Path, editors: list[str], require_review: bool = True) -> None:
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    specs_path, items_path = poc_paths(data_dir)
    specs = SpecStore(specs_path).all()
    items = ItemStore(items_path)
    done = {(i.anchor_id, i.aspect, i.editor) for i in items.all()}
    for a in astore.list():
        mine = [specs[f"{a.id}__{k}"] for k in POC_ASPECTS if f"{a.id}__{k}" in specs]
        if not mine:
            continue
        todo: list[EditSpec] = [null_spec(a.id)]
        for s in mine:
            if not s.feasible:
                print(f"[edit] skip infeasible {s.spec_id}: {s.why_not}")
            elif require_review and not s.reviewed_by:
                print(f"[edit] skip unreviewed {s.spec_id}")
            else:
                todo.append(s)
        img = astore.load_image(a)
        for ed in editors:
            for s in todo:
                if (a.id, s.aspect, ed) in done:
                    continue
                seed = stable_seed(a.id, s.aspect, ed)
                try:
                    rec, _ = make_pair(pstore, a, img, EDITOR_ALIASES[ed], s.aspect,
                                       s.full_instruction(), seed=seed,
                                       notes=f"poc spec={s.spec_id}")
                except Exception as e:
                    print(f"[edit] {a.id}/{s.aspect}/{ed}: {e}")
                    continue
                items.append(PocItem(a.id, s.aspect, ed, rec.pair_id, seed, s.spec_id))
                print(f"[edit] {a.id}/{s.aspect}/{ed} -> {rec.pair_id}")


def cmd_qc(data_dir: Path, use_judges: bool = True, redo: bool = False) -> None:
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    _, items_path = poc_paths(data_dir)
    if use_judges and not judge_models():
        print("[qc] ARCHEXSIM_QC_JUDGES is empty: only LPIPS will run")
    recs = {r.pair_id: r for r in pstore.all()}
    for it in ItemStore(items_path).all():
        rec = recs[it.pair_id]
        if rec.qc and not redo:
            continue
        anchor = astore.load_image(astore.get(it.anchor_id))
        qc = run_qc(anchor, pstore.load(rec.edited_path), it.aspect, rec.instruction,
                    use_judges=use_judges)
        pstore.update(it.pair_id, qc=qc)
        print(f"[qc] {it.anchor_id}/{it.aspect}/{it.editor}: {qc_verdict(qc, it.aspect)}")


def qc_verdict(qc: dict, aspect: str, max_severity: int = 1) -> str:
    """v0 accept rule: every judge says the change was done, other changes have severity
    <= max_severity, and image quality is ok. For null: every judge rates any change at
    severity <= max_severity (minor regeneration drift is allowed) and quality is ok.

    Returns "pass", "fail" or "unchecked" (no judge answered).
    """
    judges = qc.get("judges")
    if not isinstance(judges, dict) or not judges:
        return "unchecked"
    answers = [j for j in judges.values() if isinstance(j, dict) and "error" not in j]
    if not answers:
        return "unchecked"
    for j in answers:
        if not j.get("image_quality_ok", True):
            return "fail"
        severity = int(j.get("other_changes_severity", 0) or 0)
        if aspect == "null":
            # A regenerated image is never pixel-identical, so judges often answer "not
            # unchanged" for minor framing/tone drift. For null, pass = no judge reports a
            # change above max_severity (the drift itself is measured as the score baseline).
            if severity > max_severity:
                return "fail"
            continue
        if not j.get("requested_change_done"):
            return "fail"
        if severity > max_severity:
            return "fail"
    return "pass"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["draft", "edit", "qc"])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--model", default=os.environ.get("ARCHEXSIM_SPEC_MODEL", ""),
                    help="OpenRouter model id for drafting specs (or env ARCHEXSIM_SPEC_MODEL)")
    ap.add_argument("--editors", default="flux", help="comma list of: " + ",".join(EDITOR_ALIASES))
    ap.add_argument("--anchors", default="", help="comma list of anchor ids (default all)")
    ap.add_argument("--no-review-needed", action="store_true",
                    help="edit drafted specs without human review (for a dry run only)")
    ap.add_argument("--no-judges", action="store_true")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.step == "draft":
        if not a.model:
            raise SystemExit("set --model or ARCHEXSIM_SPEC_MODEL (an OpenRouter vision model id)")
        cmd_draft(a.data_dir, a.model, [x for x in a.anchors.split(",") if x] or None)
    elif a.step == "edit":
        eds = [e.strip() for e in a.editors.split(",") if e.strip()]
        unknown = set(eds) - set(EDITOR_ALIASES)
        if unknown:
            raise SystemExit(f"unknown editors {unknown}; choose from {list(EDITOR_ALIASES)}")
        assert all(EDITOR_ALIASES[e] in EDITORS for e in eds)
        cmd_edit(a.data_dir, eds, require_review=not a.no_review_needed)
    else:
        cmd_qc(a.data_dir, use_judges=not a.no_judges, redo=a.redo)


if __name__ == "__main__":
    main()
