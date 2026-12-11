"""LoRA on the vision blocks of a Qwen3-VL model (the LLM stays untouched).

``gain`` scales every adapter update: 0 = the original model exactly, 1 = the trained adapter,
values in between = WiSE-FT style weight-space interpolation between the two (for LoRA the
interpolation of the merged weights W + g * BA is exact). Saved adapters hold only A and B.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch
import torch.nn as nn

TARGETS = ("qkv", "proj", "linear_fc1", "linear_fc2")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scale, self.gain = r, alpha / r, 1.0
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32,
                                          device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32,
                                          device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        if self.gain == 0.0:
            return y
        return y + ((x.to(self.A.dtype) @ self.A.T) @ self.B.T).to(y.dtype) * (self.scale * self.gain)


def vision_module(model: nn.Module) -> nn.Module:
    for name, m in model.named_modules():
        if name.endswith("visual") and hasattr(m, "blocks"):
            return m
    raise RuntimeError("no vision tower with .blocks found (expected Qwen-VL style model.visual)")


def parse_blocks(spec: str, n: int) -> list[int]:
    """'all' | 'last:K' | '0,5,11' -> block indices."""
    if spec == "all":
        return list(range(n))
    m = re.fullmatch(r"last:(\d+)", spec)
    if m:
        return list(range(max(0, n - int(m.group(1))), n))
    return sorted({int(x) for x in spec.split(",") if x.strip()})


def add_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, blocks: str = "all",
             targets: tuple[str, ...] = TARGETS) -> list[str]:
    """Freeze the whole model, then put LoRA on the chosen vision blocks. Returns module names."""
    for p in model.parameters():
        p.requires_grad_(False)
    vis = vision_module(model)
    names = []
    for i in parse_blocks(blocks, len(vis.blocks)):
        for mname, mod in list(vis.blocks[i].named_modules()):
            for cname, child in list(mod.named_children()):
                if isinstance(child, nn.Linear) and cname in targets:
                    setattr(mod, cname, LoRALinear(child, r, alpha))
                    names.append(f"blocks.{i}.{mname + '.' if mname else ''}{cname}")
    if not names:
        raise RuntimeError("no LoRA target found in the vision blocks")
    return names


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    vis = vision_module(model)
    return {n: m for n, m in vis.named_modules() if isinstance(m, LoRALinear)}


def set_gain(model: nn.Module, gain: float) -> None:
    for m in lora_modules(model).values():
        m.gain = float(gain)


def adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for n, m in lora_modules(model).items():
        out[f"{n}.A"] = m.A.detach().cpu().clone()
        out[f"{n}.B"] = m.B.detach().cpu().clone()
    return out


def load_adapter_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    mods = lora_modules(model)
    want = {k.rsplit(".", 1)[0] for k in state}
    if want != set(mods):
        raise RuntimeError(f"adapter does not match the model: {len(want)} vs {len(mods)} modules")
    with torch.no_grad():
        for n, m in mods.items():
            m.A.copy_(state[f"{n}.A"])
            m.B.copy_(state[f"{n}.B"])


def save_adapter(model: nn.Module, out: Path, cfg: dict) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in adapter_state(model).items()}, str(out / "adapter.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))


def read_adapter(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "adapter_config.json").read_text())
    return cfg, load_file(str(path / "adapter.safetensors"))
