"""Conditional facade encoder trained from aspect-wise MLLM descriptions.

f(image, condition) -> unit vector in the text space of the base model, so that
cos(f(A, c), f(B, c)) is a condition-aware similarity. Trained with InfoNCE against
teacher sentences (v5 prompt: 6 categories + composition x L1-L3), with negatives from
other images AND from the same image's other categories (cross-aspect negatives).

- data.py   : read descriptions.jsonl (one per teacher), split, condition texts (no torch)
- model.py  : SigLIP 2 vision tower + LoRA + condition prefix token (torch, transformers)
- train.py  : CLI: encode-text | train | eval
"""
