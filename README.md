# ArchExSim

Condition-aware similarity for building facade images: given two images and a
sentence that names what to compare (e.g. "the arrangement of the windows"),
how similar are they *in that respect*?

This repository currently holds the **evaluation-set workbench**, a small web
app for building counterfactual facade pairs (one aspect changed at a time) and
checking them with baseline scorers. The same parts (editors, scorers, pair
records) will back the public demo: two images + a condition sentence → similarity.

> Status: early research code (v0). Interfaces may change.

## ArchSim lab (demo + experiment UI)

`python apps/lab.py` (Windows: `scripts\run_lab.ps1`) opens http://127.0.0.1:7862 on this computer only.

1. **이미지 만들기·판정**: the what-if edit lab (several OpenRouter models and seeds, judge each result);
   "비교 탭으로" sends the original (A) and a result (B) to tab 2.
2. **표현 단위 비교**: A, B and one criterion sentence per line -> a criterion x method grid of raw
   similarities and, per method, the rank of each criterion for this pair. Tick baselines on and off;
   the grid re-computes and cached embeddings make switching quick. Optional reference images give B's
   rank among them. "Colab으로 보내기" queues the same comparison for `scripts/colab_runner.py`.
3. **실험 기록**: every comparison (local or Colab) as one line of `compare_runs.jsonl`; reopen any run.

Methods: DIOR on Qwen3-VL-2B (+ attribute-split, mid-layer), DIOR 7B, teacher-ask, CLIP / SigLIP2
(+ text gap), DINOv2, SSCD, localize-then-compare (Qwen3-VL-2B box -> DINOv2 crop), MLLM direct 1-7
score. Add one with `archexsim.lab.compare.register(...)` (see `src/archexsim/lab/methods.py`).
Records and images stay in the lab dir (private case folder when one is set), never in the repo.

## Mini PoC

The task-definition proof of concept (counterfactual pairs, training-free baselines,
order metrics without human labels, case-law probe) lives in `src/archexsim/poc/`;
see [`poc/README.md`](poc/README.md).

## What the workbench does

1. **Anchors**: add an anchor photo with its source URL, author and license
   (GLDv2 CC0 / CC BY, or your own photos).
2. **Edit**: choose one aspect (position/layout, size/proportion, count, shape,
   roof, material), write the instruction, optionally paint a mask, then run the
   edit or a **null edit** (same editor, "change nothing", to measure the
   editor's own drift). Anchor and result are shown side by side.
3. **QC + scores**: LPIPS outside the mask, two MLLM judges (optional, via
   OpenRouter), and baseline scorers (CLIP, DINOv2, LPIPS; TPIPS if you install it).
4. **Record**: every pair is appended to `data/pairs.jsonl` with aspect,
   instruction, editor, model id/version, seed, date, anchor source and
   license, mask, QC, scores, status and usage restriction.
5. **Compare**: two arbitrary images + a condition → scores (seed of the demo).

## Quick start

```bash
pip install -e '.[scorers,dev]'        # add ,flux on a GPU machine
cp .env.example .env                   # put your keys in .env (never commit it)
python apps/workbench.py               # http://127.0.0.1:7860
```

On Google Colab, open `notebooks/colab_workbench.ipynb` (keys go into Colab
Secrets; data is kept on Google Drive).

Without any key or GPU you can still use the `identity (test)` editor and the
record/QC flow to check the pipeline.

## Editors

| Editor | Runs on | License / terms | Outputs usable for training? |
|---|---|---|---|
| `openrouter` (Nano Banana via OpenRouter Image API) | API | Google generative AI terms | **No: evaluation only** (`usage_restriction: eval_only`) |
| `flux2-klein-4b` (FLUX.2 [klein] 4B) | GPU (Colab) | Apache-2.0 | Yes |
| `identity` | CPU | - | test only |

Add a backend by subclassing `archexsim.editors.Editor` and registering it in
`archexsim/editors/__init__.py`. Not used on purpose: FLUX.2 klein 9B
(non-commercial license) and HunyuanImage 3.0 (license territory excludes the EU).

## Scorers

`score(a, b, condition) -> ScoreResult`. Baselines that ignore the condition
report `uses_condition: false`.

| Scorer | Weights / code license |
|---|---|
| CLIP (`openai/clip-vit-base-patch32`) | MIT |
| DINOv2 (`facebook/dinov2-base`) | Apache-2.0 |
| LPIPS | BSD-2 |
| TPIPS (optional) | Adobe Research License, non-commercial. **Not bundled**: install it yourself and set `ARCHEXSIM_TPIPS_IMPORT=module:function` |

## Data and licenses

- Images are never committed (`data/` is git-ignored).
- Keep the anchor license on every pair; only CC0 / CC BY / own photos may be
  shown in a public demo or released.
- Outputs of commercial image APIs are marked `eval_only` and must not be used
  to train the encoder.
- API keys are read from environment variables only and are never written to
  records.

## Layout

```
src/archexsim/
  anchors.py      anchor images + source/license (data/anchors.csv)
  aspects.py      single-aspect edit types and instruction templates
  editors/        editing backends (OpenRouter, FLUX.2 klein 4B, identity)
  scorers/        similarity scorers (CLIP, DINOv2, LPIPS, optional TPIPS)
  qc.py           LPIPS outside mask + MLLM judges
  pairs.py        pair record schema + append-only jsonl store
  pipeline.py     edit -> composite -> save -> record
apps/workbench.py Gradio app
notebooks/        Colab launcher
```

## License

Code: Apache-2.0 (see `LICENSE`). Third-party models and datasets keep their
own licenses.
