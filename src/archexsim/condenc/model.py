"""Conditional encoder on the Qwen3-VL vision tower.

    f(x, c) = normalize( W [ mean(M); attnpool_c(M) ] ),   M = merger tokens of ViT(x | c)

- ViT(x | c): the Qwen3-VL vision tower (frozen) with LoRA on its linear layers, and the
  condition added to every patch token at the input of a few blocks (FiLM-style shift,
  zero-initialised gates, so training starts from the original model).
- attnpool_c: attention pooling over the merger tokens with a query made from c.
- Features come from the merger output: in the CPU prototype (2026-12-06) the pre-merger
  features gave category heads with correlation 0.99 (no separation).
- c is a text embedding of the condition (Qwen3-VL-Embedding-2B text side); the empty
  condition uses a learned null vector.

Base weights default to the vision tower inside Qwen/Qwen3-VL-Embedding-2B (Apache-2.0), the
same tower the qwen3vlemb baseline uses, so "trained tower vs whole frozen MLLM embedder"
starts from identical weights.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_BASE = "Qwen/Qwen3-VL-Embedding-2B"
LORA_TARGETS = ("qkv", "proj", "linear_fc1", "linear_fc2")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + (x.to(self.A.dtype) @ self.A.T @ self.B.T).to(y.dtype) * self.scale


def add_lora(module: nn.Module, r: int, alpha: float, targets=LORA_TARGETS) -> int:
    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, alpha))
            n += 1
        else:
            n += add_lora(child, r, alpha, targets)
    return n


def load_vision_tower(base: str = DEFAULT_BASE, dtype=torch.bfloat16):
    """Vision tower + its image processor, without the language model."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoImageProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    path = Path(snapshot_download(base, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    cfg = AutoConfig.from_pretrained(path).vision_config
    vis = Qwen3VLVisionModel(cfg)
    sd = {}
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "pt") as st:
            for k in st.keys():
                if "visual." in k:
                    sd[k.split("visual.", 1)[1]] = st.get_tensor(k)
    missing, unexpected = vis.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"vision weights do not match: missing {missing[:5]} unexpected {unexpected[:5]}")
    proc = AutoImageProcessor.from_pretrained(path)
    return vis.to(dtype), proc


def _merger_tokens(o, width: int) -> torch.Tensor:
    """Merger output from Qwen3VLVisionModel across transformers versions: newer ones return a
    ModelOutput with pooler_output = merger tokens; older ones a tuple (merger tokens, deepstack)."""
    t = getattr(o, "pooler_output", None)
    if isinstance(t, torch.Tensor) and t.shape[-1] == width:
        return t
    for t in (o if isinstance(o, (tuple, list)) else o.to_tuple()):
        if isinstance(t, torch.Tensor) and t.shape[-1] == width:
            return t
    raise RuntimeError("could not find the merger output in the vision tower output")


class CondEncoder(nn.Module):
    def __init__(self, vis: nn.Module, cond_dim: int, out_dim: int, lora_r: int = 16,
                 lora_alpha: float = 32.0, film_blocks: tuple[int, ...] | None = None,
                 unfreeze_last: int = 0, full_ft: bool = False):
        """ViT adaptation: LoRA on every block (lora_r > 0), and/or the last ``unfreeze_last``
        blocks + merger trained in full, or ``full_ft`` = every ViT weight trained."""
        super().__init__()
        for p in vis.parameters():
            p.requires_grad_(full_ft)
        if not full_ft and unfreeze_last > 0:
            for blk in list(vis.blocks)[-unfreeze_last:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
            for p in vis.merger.parameters():
                p.requires_grad_(True)
        self.n_lora = add_lora(vis, lora_r, lora_alpha) if lora_r > 0 and not full_ft else 0
        self.vis = vis
        blocks = vis.blocks
        hid = vis.config.hidden_size
        mdim = vis.config.out_hidden_size  # merger output width
        n = len(blocks)
        self.film_blocks = tuple(film_blocks) if film_blocks is not None else (0, n // 3, 2 * n // 3)
        self.film = nn.ModuleList([nn.Linear(cond_dim, hid) for _ in self.film_blocks])
        for lin in self.film:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.null_cond = nn.Parameter(torch.zeros(cond_dim))
        self.q = nn.Linear(cond_dim, mdim)
        self.out = nn.Linear(2 * mdim, out_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.05)))
        self._shift: list[torch.Tensor | None] = [None] * len(self.film_blocks)
        for j, b in enumerate(self.film_blocks):
            blocks[b].register_forward_pre_hook(self._make_hook(j), with_kwargs=True)
        self.cfg = {"cond_dim": cond_dim, "out_dim": out_dim, "lora_r": lora_r,
                    "lora_alpha": lora_alpha, "film_blocks": list(self.film_blocks),
                    "unfreeze_last": unfreeze_last, "full_ft": full_ft}

    def _make_hook(self, j):
        def hook(module, args, kwargs):
            s = self._shift[j]
            if s is None:
                return None
            if args:
                return (args[0] + s.to(args[0].dtype), *args[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = kwargs["hidden_states"] + s.to(kwargs["hidden_states"].dtype)
            return args, kwargs
        return hook

    def trainable_state(self) -> dict:
        keep = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in keep}

    def forward(self, pixel_values, grid_thw, cond: torch.Tensor, has_cond: torch.Tensor):
        """pixel_values/grid_thw as the Qwen processor returns them for B images; cond (B, D)
        condition embeddings; has_cond (B,) bool (False -> learned null condition)."""
        cond = torch.where(has_cond[:, None], cond, self.null_cond[None].to(cond.dtype)).float()
        per_img = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).long()
        for j, lin in enumerate(self.film):
            self._shift[j] = torch.repeat_interleave(lin(cond), per_img, dim=0)
        try:
            o = self.vis(pixel_values, grid_thw=grid_thw)
        finally:
            self._shift = [None] * len(self.film)
        merged = _merger_tokens(o, self.vis.config.out_hidden_size)
        m = self.vis.config.spatial_merge_size ** 2
        chunks = torch.split(merged.float(), (per_img // m).tolist(), dim=0)
        q = self.q(cond)
        pooled = []
        for i, tok in enumerate(chunks):
            w = torch.softmax(tok @ q[i] / math.sqrt(tok.shape[-1]), dim=0)
            pooled.append(torch.cat([tok.mean(0), (w[:, None] * tok).sum(0)]))
        return F.normalize(self.out(torch.stack(pooled)), dim=-1)


def info_nce(z: torch.Tensor, t: torch.Tensor, logit_scale: torch.Tensor,
             same_target: torch.Tensor | None = None) -> torch.Tensor:
    """Symmetric InfoNCE. z (N, D) queries, t (N, D) their targets. Every other target in the
    batch is a negative, including the same image's other categories. ``same_target`` (N, N)
    bool marks pairs that share the identical sentence (masked out as negatives)."""
    lg = logit_scale.exp().clamp(max=100) * z @ t.T
    if same_target is not None:
        eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
        lg = lg.masked_fill(same_target & ~eye, float("-inf"))
    y = torch.arange(len(z), device=z.device)
    return (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2


def save(model: CondEncoder, out: Path, extra: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.trainable_state(), out / "trainable.pt")
    (out / "config.json").write_text(json.dumps({**model.cfg, **extra}, indent=2))


def load(ckpt: Path, device="cuda", dtype=torch.bfloat16):
    cfg = json.loads((Path(ckpt) / "config.json").read_text())
    vis, proc = load_vision_tower(cfg.get("base", DEFAULT_BASE), dtype)
    model = CondEncoder(vis, cfg["cond_dim"], cfg["out_dim"], cfg["lora_r"], cfg["lora_alpha"],
                        tuple(cfg["film_blocks"]), cfg.get("unfreeze_last", 0),
                        cfg.get("full_ft", False))
    missing = model.load_state_dict(torch.load(Path(ckpt) / "trainable.pt", map_location="cpu"),
                                    strict=False)
    if missing.unexpected_keys:
        raise RuntimeError(f"unexpected keys in checkpoint: {missing.unexpected_keys[:5]}")
    return model.to(device).eval(), proc, cfg
