"""Mini proof-of-concept (PoC) for the ArchSim task definition v0.

Pieces, in the order they run:

- ``commons``: find anchor candidates on Wikimedia Commons (the image source of
  GLDv2) with a license filter (CC0 / CC BY / public domain only).
- ``spec``: per anchor and aspect, an edit instruction plus condition sentences
  at four levels (L0 name, L1 relation, L2 specified relation, L3 individual
  configuration) that describe the *original* feature of the anchor.
- ``build``: run the edits (one per aspect + a null edit) for each editor,
  record them in ``pairs.jsonl`` and a PoC manifest, then run QC.
- ``embedders``: training-free baselines (CLIP, SigLIP 2, DINOv2, DIOR-style
  prompt embedding, Qwen3-VL-Embedding) behind one interface.
- ``evaluate``: order-based metrics that need no human labels
  (aspect sensitivity, condition swap, null check) with bootstrap CIs.
- ``run``: score everything and write the report; also scores the case-law probe.
"""

LEVELS = ("L0", "L1", "L2", "L3")
POC_ASPECTS = ("position", "size", "count", "shape", "material")
