"""Make PoC progress and results easy to hand over (to a person or to Claude).

Two pieces:

- ``run_logged(cmd, log)``: run a step, show its output live, and append it with a
  header (time, git commit, command) to ``<ROOT>/logs/<name>.log``.
- ``bundle``: one zip with everything needed to follow the PoC without opening
  Drive: ``STATUS.md`` (where the PoC stands), the latest run's report and CSVs,
  specs and QC records (text), step logs, and small contact sheets of the pairs.

What is never in the bundle: full-size images, case-law images (internal use
only), keys. Text files are scanned and anything shaped like an API key is
redacted before zipping.

    python -m archexsim.poc.share --root <ROOT> --data-dir <DATA_DIR>
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from ..anchors import AnchorStore
from ..pairs import PairStore
from . import POC_ASPECTS
from .build import ItemStore, poc_paths, qc_verdict
from .spec import SpecStore

SECRET_PATTERNS = [
    re.compile(r"sk-or-[A-Za-z0-9\-_]{10,}"),     # OpenRouter
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),  # GitHub fine-grained
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),    # GitHub classic
    re.compile(r"hf_[A-Za-z0-9]{20,}"),           # Hugging Face
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_.]{20,}"),
]
TEXT_SUFFIXES = {".md", ".csv", ".json", ".jsonl", ".txt", ".log"}


def redact(text: str) -> str:
    for p in SECRET_PATTERNS:
        text = p.sub("[REDACTED]", text)
    return text


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_head() -> str:
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def run_logged(cmd: str | list[str], log: str | Path) -> int:
    """Run a shell step, stream its output, and append it (redacted) to ``log``."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    shown = cmd if isinstance(cmd, str) else " ".join(cmd)
    with log.open("a", encoding="utf-8") as f:
        f.write(redact(f"\n=== {_now()} | commit {_git_head()} | {shown}\n"))
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:  # type: ignore[union-attr]
            sys.stdout.write(line)
            f.write(redact(line))
        code = p.wait()
        f.write(f"=== exit {code}\n")
    return code


# ------------------------------------------------------------------ status
def status_md(root: Path, data_dir: Path) -> str:
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    specs_path, items_path = poc_paths(data_dir)
    anchors = astore.list()
    specs = list(SpecStore(specs_path).all().values())
    items = ItemStore(items_path).all()
    recs = {r.pair_id: r for r in pstore.all()}

    out = [f"# ArchSim PoC status ({_now()})", "", f"- code commit: {_git_head()}",
           f"- anchors: {len(anchors)} (licenses: "
           f"{dict(Counter(a.license for a in anchors))})"]
    reviewed = [s for s in specs if s.reviewed_by]
    changed = Counter(f for s in specs for f in s.edited_fields)
    out += [f"- specs: {len(specs)} drafted, {len(reviewed)} reviewed, "
            f"{sum(not s.feasible for s in specs)} marked infeasible",
            f"- fields changed by the reviewer: {dict(changed) or 'none'}",
            f"- specs with automatic warnings: "
            f"{sum(bool(s.problems()) for s in specs)}", ""]

    out += ["## Edits and QC (pass / fail / unchecked)", "",
            "| editor | " + " | ".join(["null", *POC_ASPECTS]) + " |",
            "| --- | " + " | ".join("---" for _ in range(len(POC_ASPECTS) + 1)) + " |"]
    for ed in sorted({i.editor for i in items}):
        cells = []
        for asp in ["null", *POC_ASPECTS]:
            v = Counter(qc_verdict(recs[i.pair_id].qc, asp) for i in items
                        if i.editor == ed and i.aspect == asp and i.pair_id in recs)
            cells.append(f"{v['pass']}/{v['fail']}/{v['unchecked']}")
        out.append(f"| {ed} | " + " | ".join(cells) + " |")
    if not items:
        out.append("| (no edits yet) |" + " |" * (len(POC_ASPECTS) + 1))

    runs = sorted((root / "runs").glob("*/report.md")) if (root / "runs").exists() else []
    out += ["", "## Runs", ""]
    out += [f"- {r.parent.name}" for r in runs] or ["- none yet"]
    logs = sorted((root / "logs").glob("*.log")) if (root / "logs").exists() else []
    errs = []
    for lg in logs:
        for line in lg.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.search(r"Traceback|Error|error |=== exit [1-9]", line):
                errs.append(f"{lg.name}: {line.strip()[:200]}")
    out += ["", "## Errors seen in logs (last 15)", ""]
    out += [f"- {e}" for e in errs[-15:]] or ["- none"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ contact sheets
def contact_sheets(data_dir: Path, height: int = 160) -> dict[str, bytes]:
    """One small JPEG per anchor: rows = editors, columns = anchor, null, 5 aspects."""
    astore, pstore = AnchorStore(data_dir), PairStore(data_dir)
    items = ItemStore(poc_paths(data_dir)[1]).all()
    recs = {r.pair_id: r for r in pstore.all()}
    cols = ["anchor", "null", *POC_ASPECTS]
    out = {}
    for anchor_id in sorted({i.anchor_id for i in items}):
        a_img = astore.load_image(astore.get(anchor_id))
        w = max(1, round(a_img.width * height / a_img.height))
        editors = sorted({i.editor for i in items if i.anchor_id == anchor_id})
        sheet = Image.new("RGB", (80 + w * len(cols), 18 + (height + 4) * len(editors)), "white")
        d = ImageDraw.Draw(sheet)
        for c, name in enumerate(cols):
            d.text((80 + c * w + 2, 3), name, fill="black")
        for r, ed in enumerate(editors):
            y = 18 + r * (height + 4)
            d.text((2, y + height // 2), ed, fill="black")
            sheet.paste(a_img.resize((w, height)), (80, y))
            for c, asp in enumerate(cols[1:], start=1):
                it = next((i for i in items if i.anchor_id == anchor_id and i.editor == ed
                           and i.aspect == asp), None)
                if it is None or it.pair_id not in recs:
                    continue
                rec = recs[it.pair_id]
                sheet.paste(pstore.load(rec.edited_path).resize((w, height)), (80 + c * w, y))
                v = qc_verdict(rec.qc, asp)
                color = {"pass": "green", "fail": "red"}.get(v, "gray")
                d.rectangle((80 + c * w, y, 80 + c * w + 40, y + 12), fill=color)
                d.text((80 + c * w + 2, y), v[:4], fill="white")
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=80)
        out[anchor_id] = buf.getvalue()
    return out


# ------------------------------------------------------------------ bundle
def bundle(root: Path, data_dir: Path, run: Path | None = None, sheets: bool = True,
           case_dir: Path | None = None, whatif_config: Path | None = None,
           probe_file: Path = Path("poc/case_probe.json")) -> Path:
    """``case_dir`` given = also add small case-law sheets (case_sheets/*.jpg): judgment and
    news images and what-if edits, downscaled, for internal checking only (§60d). Leave it
    out for any bundle that may leave the research team."""
    root, data_dir = Path(root), Path(data_dir)
    if run is None and (root / "runs").exists():
        runs = sorted(p for p in (root / "runs").iterdir() if (p / "report.md").exists())
        run = runs[-1] if runs else None
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    out = root / "share" / f"poc_bundle_{stamp}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    files: list[tuple[Path, str]] = []
    specs_path, items_path = poc_paths(data_dir)
    for p, arc in [(specs_path, "data/specs.jsonl"), (items_path, "data/poc_items.jsonl"),
                   (data_dir / "pairs.jsonl", "data/pairs.jsonl"),
                   (data_dir / "anchors.csv", "data/anchors.csv"),
                   (data_dir / "poc" / "qc_overrides.csv", "data/qc_overrides.csv"),
                   (root / "specs_review.csv", "data/specs_review.csv")]:
        if p.exists():
            files.append((p, arc))
    for lg in sorted((root / "logs").glob("*.log")) if (root / "logs").exists() else []:
        files.append((lg, f"logs/{lg.name}"))
    if run is not None:
        for p in sorted(run.iterdir()):
            if p.suffix in TEXT_SUFFIXES:
                files.append((p, f"run_{run.name}/{p.name}"))

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("STATUS.md", status_md(root, data_dir))
        for p, arc in files:
            z.writestr(arc, redact(p.read_text(encoding="utf-8", errors="replace")))
        if sheets:
            for anchor_id, jpg in contact_sheets(data_dir).items():
                z.writestr(f"sheets/{anchor_id}.jpg", jpg)
        n_case = 0
        if case_dir is not None:
            from .case_whatif import case_sheets, load_config

            cfg = load_config(whatif_config) if whatif_config else None
            pcfg = json.loads(Path(probe_file).read_text(encoding="utf-8"))
            for name, jpg in case_sheets(Path(case_dir), cfg, pcfg).items():
                z.writestr(f"case_sheets/{name}.jpg", jpg)
                n_case += 1
        z.writestr("MANIFEST.json", json.dumps(
            {"created": _now(), "commit": _git_head(), "run": run.name if run else None,
             "case_sheets": n_case,
             "note": ("No full-size images, no keys. " + (
                 "case_sheets/ holds downscaled case-law images and their edits: INTERNAL "
                 "research use only (§60d), never publish. " if n_case else
                 "No case-law images. ") +
                 "Contact sheets include eval-only (Nano Banana) outputs: internal use.")},
            indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run", type=Path, help="run folder (default: latest with report.md)")
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    print(status_md(a.root, a.data_dir))
    out = bundle(a.root, a.data_dir, a.run, sheets=not a.no_sheets)
    print(f"bundle -> {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
