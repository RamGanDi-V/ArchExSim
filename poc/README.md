# Mini PoC (task definition v0)

A 1-2 week proof of concept that fixes the task definition before any training:
two facade images + a condition sentence -> aspect-conditioned similarity, checked
with counterfactual pairs and **no human similarity labels**.

| Step | Where | Output (on Google Drive, never in the repo) |
|---|---|---|
| Anchor candidates (Wikimedia Commons, CC0 / CC BY / PD only) | `python -m archexsim.poc.commons` | `candidates/`, `data/anchors.csv` |
| Edit specs + L0-L3 condition sentences (MLLM draft, human review) | `python -m archexsim.poc.build draft` | `data/poc/specs.jsonl` |
| Edits: 5 aspects + null, FLUX.2 klein 4B and Nano Banana 3 (eval only) | `python -m archexsim.poc.build edit` | `data/edits/`, `data/pairs.jsonl`, `data/poc/poc_items.jsonl` |
| QC: two MLLM judges + LPIPS | `python -m archexsim.poc.build qc` | `qc` field in `pairs.jsonl` |
| Baselines + metrics + case-law probe | `python -m archexsim.poc.run` | `runs/<date>/report.md`, CSVs, `env.txt` |

Colab: `notebooks/poc_build.ipynb`, then `notebooks/poc_baselines.ipynb`.

## Metrics (`archexsim/poc/evaluate.py`)

With anchor A, B_k = A with only aspect k edited, A0 = null edit, c_k = condition on aspect k:

1. aspect sensitivity: s(A, B_k | c_k) < s(A, B_j | c_k), j != k
2. condition swap: s(A, B_k | c_j) > s(A, B_k | c_k), j != k (condition-blind models score exactly 0.5)
3. null check: s(A, A0 | c_k) > s(A, B_k | c_k)

Reported per method x editor x condition level (L0-L3), with bootstrap 95% CIs over anchors,
plus the paired L3 - L1 gap.

## Case-law probe

`case_probe.json` lists image pairs and condition sentences taken from judgments
(Shine v. Childs, Humphreys v. Lessard, Park v. SOM complaint). It is a qualitative check only:
nothing is tuned on it. The images are not in this repository and must not be published.
None of these cases is among the 8 held-out validation cases.

## Reproducibility

Seeds are derived from (anchor, aspect, editor); `run` writes `env.txt` (pip freeze, GPU) and
`args.json` next to the results. Record the OpenRouter model ids you used (spec drafting,
QC judges) in the run notes: they are read from environment variables.

## Sharing progress and results

Each notebook step runs through `archexsim.poc.share.run_logged`, which shows the output and
appends it (keys redacted) to `<ROOT>/logs/<step>.log`. The last cell of each notebook runs
`python -m archexsim.poc.share` and downloads `poc_bundle_<time>.zip`:

| In the bundle | Why |
|---|---|
| `STATUS.md` | anchors, specs reviewed/changed, edits and QC per editor x aspect, runs, recent errors |
| `run_<time>/` | report.md, summary/per-aspect/level-gap CSVs, case_probe.csv, env.txt, args.json |
| `data/` | specs, reviewed spec sheet, PoC items, pairs.jsonl (QC answers), anchors.csv |
| `logs/` | every step's output |
| `sheets/<anchor>.jpg` | small contact sheet per anchor (anchor, null, 5 edits per editor, QC colour) |

Never in the bundle: full-size images, case-law images, keys. Drop the zip into the project
thread so the collaborator (or Claude) can read the whole state without Drive access.

## What-if edits on adjudicated pairs (protocol trial)

`poc/case_whatif.json` lists edits of the **defendant** exterior in four derivation cases (웨이브온, Shine, 테라로사, Humphreys;
never the 8 held-out cases). Each edit cites the court statement it tests:

| kind | what changes in B | expected |
|---|---|---|
| removal | a feature the court found similar is taken away | only that condition's score drops |
| transplant | B gets the plaintiff's version of a feature the court found different | only that score rises |
| irrelevant / null | weather, light / nothing | scores barely move |

`python -m archexsim.poc.case_whatif draft|edit|qc|score` (same three-model logic as the build: one spec model fits each instruction to the image, two different judge models do QC; editors FLUX.2 klein 4B and Nano Banana 3 through OpenRouter, both `eval_only`) (notebook `notebooks/poc_case_whatif.ipynb`) writes
`whatif_scores.csv`, `whatif_summary.csv` (target delta, selectivity, target rank, largest |delta| for
controls) and `report.md`. Read results only as "does the score respond to the feature the court pointed
at", never as an infringement finding. Input and edited images stay in `<case_dir>/whatif/` (private).
The final case study on the held-out cases runs only after methods and metrics are frozen.

## Main-idea check before training (2026-12-10)

The idea has three links; each is checked before the next, cheapest first.

1. **Teacher sees the change** (`notebooks/check_teacher.ipynb`): PoC and what-if images are described with the
   training-data v5 prompt at 256 px and compared category by category (`teacher-route`; `teacher-blind` = control).
   If this is not condition-selective, the descriptions must be fixed before any encoder training.
2. **Frozen features carry it** (`notebooks/train_condenc.ipynb` with `--head-only`): frozen Qwen3-VL ViT, condition only
   in the pooling head.
3. **Training the ViT helps** (same notebook, LoRA): must beat link 2 and `qwen3vlemb` on the same metrics.

Code: `archexsim.condenc` (data, model, train, teacher, PoC method `condenc`). Training data = existing v5
descriptions of AD_outdoor_imgs (never in the repo). The PoC set and the what-if probe are never trained on.
