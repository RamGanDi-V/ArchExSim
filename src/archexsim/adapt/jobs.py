"""Write the Colab runner job files for the minimal adaptation plan (docs/adapt_plan_ko.md).

    python -m archexsim.adapt.jobs --runner "G:\\My Drive\\archexsim\\runner_l4"      # on a laptop
    python -m archexsim.adapt.jobs --runner /tmp/jobs --dry-run                       # print only

Jobs (run in name order by scripts/colab_runner.py; one command each):
  adapt-00-base      featset before any training: DIOR-2B (= dior-adapt:base:0), DINOv2, CLIP   ~15 min
  adapt-01-crit      train arm "crit"    (criterion prompt -> category sentence), 3,000 images  ~45 min
  adapt-02-generic   train arm "generic" (no criterion, same sentences), control              ~45 min
  adapt-03-featset   featset after: base, crit @0.25/0.5/1, generic @0.5/1                    ~25 min
  adapt-04-catpilot  synthetic pilot + invariance, same methods (only with --catpilot-data)    ~30 min
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BRANCH = "claude/project-thread-h3ifyl"
DRIVE = "/content/drive/MyDrive/archexsim"
EVAL_METHODS = ["dior-adapt:base:0", "dior-adapt:crit:0.25", "dior-adapt:crit:0.5",
                "dior-adapt:crit:1", "dior-adapt:generic:0.5", "dior-adapt:generic:1"]


def plan(ref: str = BRANCH, drive: str = DRIVE, n_images: int = 3000, seed: int = 0,
         catpilot_data: str = "", tag: str = "v1") -> list[dict]:
    adir = f"{drive}/adapt/{tag}"
    adapters = f"crit={adir}/crit_s{seed},generic={adir}/generic_s{seed}"
    common = {"ref": ref, "extras": "poc", "env": {"PYTHONPATH": "src"}}
    train = ("python -m archexsim.adapt.train --runs-dir {drive}/data/runs_v5 "
             "--images {drive}/data/AD_outdoor_imgs --cache /content/adapt_imgs "
             "--out {adir}/{arm}_s{seed} --arm {arm} --n-images {n} --seed {seed} "
             "--batch 8 --lr 1e-4 --lora-r 16 --long-side 512 --grad-ckpt")
    feat = ("python -m archexsim.adapt.featset --sets evalsets/lookalike_v1 "
            "--cache {drive}/adapt/featset_imgs --out {adir}/featset_{when} "
            "--methods {methods} --ref dior-adapt:base:0")
    jobs = [
        {"id": f"adapt-{tag}-00-base", **common, "timeout_s": 3600,
         "cmd": feat.format(drive=drive, adir=adir, when="before",
                            methods="dior-adapt:base:0,dior-q3-2b,dinov2,clip")},
        {"id": f"adapt-{tag}-01-crit", **common, "timeout_s": 3 * 3600,
         "cmd": train.format(drive=drive, adir=adir, arm="crit", n=n_images, seed=seed)},
        {"id": f"adapt-{tag}-02-generic", **common, "timeout_s": 3 * 3600,
         "cmd": train.format(drive=drive, adir=adir, arm="generic", n=n_images, seed=seed)},
        {"id": f"adapt-{tag}-03-featset", **common, "timeout_s": 2 * 3600,
         "env": {**common["env"], "ARCHEXSIM_ADAPTERS": adapters},
         "cmd": feat.format(drive=drive, adir=adir, when="after", methods=",".join(EVAL_METHODS))},
    ]
    if catpilot_data:
        jobs.append({"id": f"adapt-{tag}-04-catpilot", **common, "timeout_s": 2 * 3600,
                     "env": {**common["env"], "ARCHEXSIM_ADAPTERS": adapters},
                     "cmd": (f"python -m archexsim.poc.catpilot score --data-dir {catpilot_data} "
                             f"--out {adir}/catpilot --qc-rule category --invariance "
                             f"--levels L1,L2,L3 --methods {','.join(EVAL_METHODS)}")})
    return jobs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runner", required=True, help="local copy of the Drive runner folder")
    ap.add_argument("--ref", default=BRANCH)
    ap.add_argument("--drive", default=DRIVE, help="archexsim folder as Colab sees it")
    ap.add_argument("--n-images", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--catpilot-data", default="", help="catpilot --data-dir on Drive (Colab path)")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--only", default="", help="comma list of job-id suffixes, e.g. 00-base")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    jobs = plan(a.ref, a.drive, a.n_images, a.seed, a.catpilot_data, a.tag)
    if a.only:
        keep = tuple(a.only.split(","))
        jobs = [j for j in jobs if j["id"].endswith(keep)]
    for j in jobs:
        if a.dry_run:
            print(json.dumps(j, indent=2))
            continue
        d = Path(a.runner) / "jobs"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{j['id']}.json").write_text(json.dumps(j, indent=2), encoding="utf-8")
        print("wrote", d / f"{j['id']}.json")


if __name__ == "__main__":
    main()
