"""The trained conditional encoder as a PoC ``Method`` ("condenc"), so it is scored by the same
order metrics and what-if probe as the training-free baselines.

Checkpoint: argument or env ARCHEXSIM_CONDENC_CKPT (a folder written by condenc.train).
Condition texts are embedded first with the frozen Qwen3-VL-Embedding-2B text side (then
unloaded), the vision tower is loaded after, so both never sit on the GPU together.
"""

from __future__ import annotations

import gc
import os

import numpy as np

from ..poc.embedders import _PerCondition


class CondEnc(_PerCondition):
    def __init__(self, ckpt: str | None = None, batch: int = 32, name: str = "condenc"):
        super().__init__()
        self.ckpt = ckpt or os.environ.get("ARCHEXSIM_CONDENC_CKPT", "")
        self.batch, self._name = batch, name
        self._m = None
        self.cvec: dict[str, np.ndarray | None] = {}

    @property
    def name(self):
        return self._name

    def _cond_vectors(self, texts: set[str], dim: int) -> None:
        todo = sorted(t for t in texts if t and t not in self.cvec)
        self.cvec[""] = None
        if not todo:
            return
        from ..condenc.train import embed_texts
        from ..poc.embedders import load_qwen3vl_embedder

        emb = load_qwen3vl_embedder()
        for t, v in zip(todo, embed_texts(todo, dim, 32, emb)):
            self.cvec[t] = v.astype(np.float32)
        del emb
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load(self):
        if self._m is None:
            if not self.ckpt:
                raise RuntimeError("set ARCHEXSIM_CONDENC_CKPT to a trained checkpoint folder")
            import torch

            from .model import load
            from .train import Pixels

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, proc, cfg = load(self.ckpt, device)
            self._m = (model, Pixels(proc, "."), device)
        return self._m

    def prepare(self, needed):
        import json
        from pathlib import Path

        dim = json.loads((Path(self.ckpt) / "config.json").read_text())["cond_dim"]
        self._cond_vectors({self.conds.get(c, "") for _, c in needed}, dim)
        super().prepare(needed)

    def _embed(self, imgs, texts):
        from .train import encode

        model, pixels, device = self._load()
        return encode(model, pixels, list(imgs), [self.cvec.get(t or "") for t in texts], device,
                      self.batch)
