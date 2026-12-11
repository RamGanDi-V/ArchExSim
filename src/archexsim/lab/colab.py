"""Send a lab comparison to the Colab runner and bring the result back.

The lab (on the laptop) writes, under the local copy of the Drive runner folder
(``$ARCHEXSIM_RUNNER_LOCAL``, e.g. ``G:\\My Drive\\archexsim\\runner``):

    inputs/<job id>/spec.json + A.png, B.png, ref_*.png
    jobs/<job id>.json     cmd = python -m archexsim.lab.colab run inputs/<job id>

``scripts/colab_runner.py`` on Colab runs it; ``run`` computes the comparison exactly like the lab
and writes ``results/<job id>/compare_runs.jsonl``. ``collect`` (the lab's "Colab 결과 가져오기"
button) appends finished runs to the local record, once each.

Use ``runner_l4`` as the runner folder for methods that need a big GPU (DIOR 7B).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image


def runner_local() -> Path:
    p = os.environ.get("ARCHEXSIM_RUNNER_LOCAL")
    if not p:
        raise RuntimeError("ARCHEXSIM_RUNNER_LOCAL is not set (e.g. G:\\My Drive\\archexsim\\runner)")
    return Path(p)


def current_ref() -> str:
    ref = os.environ.get("ARCHEXSIM_JOB_REF")
    if ref:
        return ref
    out = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return out or "main"


def send(a: Image.Image, b: Image.Image, criteria: list[str], methods: list[str],
         references: list[Image.Image] | None = None, sources: dict | None = None, note: str = "",
         runner: Path | None = None, ref: str | None = None) -> str:
    from . import compare

    root = runner or runner_local()
    for im in [a, b, *(references or [])]:  # so the local record can show them when results return
        compare.store_image(im)
    jid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-lab-" + uuid.uuid4().hex[:4]
    d = root / "inputs" / jid
    d.mkdir(parents=True)
    a.convert("RGB").save(d / "A.png")
    b.convert("RGB").save(d / "B.png")
    refs = []
    for k, r in enumerate(references or []):
        r.convert("RGB").save(d / f"ref_{k:02d}.png")
        refs.append(f"ref_{k:02d}.png")
    (d / "spec.json").write_text(json.dumps({"criteria": criteria, "methods": methods, "references": refs,
                                             "sources": sources or {}, "note": note}, ensure_ascii=False,
                                            indent=1), encoding="utf-8")
    (root / "jobs").mkdir(exist_ok=True)
    job = {"id": jid, "cmd": f"python -m archexsim.lab.colab run inputs/{jid}", "ref": ref or current_ref(),
           "extras": "poc,scorers", "timeout_s": 3600}
    tmp = root / "jobs" / f"{jid}.json.tmp"
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    os.replace(tmp, root / "jobs" / f"{jid}.json")
    return jid


def status(runner: Path | None = None) -> list[dict]:
    """Lab jobs and where they are (jobs / running / done / failed)."""
    root = runner or runner_local()
    out = []
    for state in ("jobs", "running", "done", "failed"):
        for f in sorted((root / state).glob("*-lab-*.json")) if (root / state).exists() else []:
            out.append({"id": f.stem, "state": state})
    return out


def collect(runner: Path | None = None) -> int:
    """Append runs from finished Colab jobs to the local record (each run once). Returns how many."""
    from . import compare

    root = runner or runner_local()
    have = {r["run_id"] for r in compare.read_runs()}
    n = 0
    for f in sorted((root / "results").glob("*-lab-*/compare_runs.jsonl")) if (root / "results").exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["run_id"] in have:
                continue
            rec["colab_job"] = f.parent.name
            with open(compare.runs_path(), "a", encoding="utf-8") as out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            have.add(rec["run_id"])
            n += 1
    return n


def run(spec_dir: str) -> None:
    """Runs on Colab (via the runner): compute the comparison, write it to the job's result dir."""
    from . import compare

    base = Path(os.environ.get("ARCHEXSIM_RUNNER_DIR", "/content/drive/MyDrive/archexsim/runner"))
    d = Path(spec_dir) if Path(spec_dir).is_absolute() else base / spec_dir
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    result = Path(os.environ.get("ARCHEXSIM_RESULT_DIR", d))
    os.environ["ARCHEXSIM_LAB_DIR"] = str(result / "lab")  # images + record for this job only
    img = lambda n: Image.open(d / n).convert("RGB")  # noqa: E731
    rec = compare.Lab().compare(img("A.png"), img("B.png"), spec["criteria"], spec["methods"],
                                [img(r) for r in spec["references"]], spec.get("sources"),
                                spec.get("note", ""), progress=lambda f, desc="": print(f"{f:.0%} {desc}", flush=True))
    (result / "compare_runs.jsonl").write_text(json.dumps(compare.asdict(rec), ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    for row in compare.table(compare.asdict(rec)):
        print(row)
    if rec.errors:
        print("errors:", rec.errors)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        sys.exit("usage: python -m archexsim.lab.colab run <inputs/job id>")
