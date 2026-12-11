# Read-then-compare experiments (2026-12-11)

Scripts behind `/mnt/project-files/readcompare/README.md` (project files). CPU only.

Data: `set_F1.json`, `set_F2.json` and `pool/` from the project folder `figures/feature_check/`
(CC0 PD12M photos; look-alike candidates per query; Claude-only labels). Untar
`pool/exterior2563_512px.tar` and point `RC_POOL` at the `ext512` folder; `RC_SETS` at the
feature_check folder; outputs go to `RC_WORK` (default `/tmp/rtc`).

| step | script | what |
|---|---|---|
| 1 | `clipread.py clipL` / `clipread.py siglip2` | image + criterion/sub-attribute caption embeddings |
| 2 | `eval_clip.py clipL siglip2` | (d) zero-shot presence and its combinations |
| 3 | `run_qwen_yes.py` | (a)+(b) Qwen3-VL-2B yes-minus-no logit for the criterion, 5 sub-questions and a neutral question; image prefix encoded once (`qwen_yes.py`) |
| 4 | `eval_qwen.py F1 F2` | presence, pair rules, calibrations (grey image, neutral question, within-set z) |
| 5 | `run_describe.py F1` + embed | (c) local teacher-ask: describe only the pointed element, compare texts |
| 6 | `eval_impl_*.py` | among buildings that all HAVE F1: implementation agreement (`f1_impl_labels.txt`) |

Questions and captions (`qs.py`) were written before any score was computed.
