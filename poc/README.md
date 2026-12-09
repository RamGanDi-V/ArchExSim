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
