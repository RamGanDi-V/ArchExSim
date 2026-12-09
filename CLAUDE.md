# Notes for Claude

- Own code is Apache-2.0. Do not add AGPL/GPL code (e.g. Ultralytics YOLO) or code without a license (InDiReCT, FLAIR, CLAY: reimplement, never copy).
- TPIPS (Adobe Research License) stays an optional external install; never vendor it.
- Never use HunyuanImage 3.0 or FLUX.2 klein 9B.
- Outputs from commercial image APIs (Nano Banana etc.) must keep `usage_restriction="eval_only"`.
- API keys come only from env vars / Colab Secrets. Never write them to files, records or logs.
- Never commit images or `data/` contents.
- Run `pytest -q` before committing.
