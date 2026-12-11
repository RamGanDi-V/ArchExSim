"""DIOR (criterion prompt -> last-token hidden state) on a Qwen3-VL whose vision tower carries a
trained LoRA adapter, at a chosen gain (0 = original model, 1 = adapter, between = WiSE-FT).

Method names: ``dior-adapt:<tag>:<gain>``, e.g. ``dior-adapt:crit:0.5``. ``<tag>`` is looked up in
``$ARCHEXSIM_ADAPTERS`` ("crit=/path/a,generic=/path/b"); ``base`` needs no adapter (gain ignored).
All such methods share ONE loaded model (adapter weights are swapped in before each batch), so a
gain sweep over several adapters costs one model's memory.
"""

from __future__ import annotations

import os

from ..poc.embedders import Dior

_SHARED: dict = {}  # (model_id, lora_r, lora_alpha, blocks) -> (model, proc)


def adapter_paths() -> dict[str, str]:
    raw = os.environ.get("ARCHEXSIM_ADAPTERS", "")
    out = {}
    for part in raw.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class DiorAdapted(Dior):
    def __init__(self, tag: str, gain: float, model_id: str | None = None, **kw):
        self.tag, self.gain = tag, float(gain)
        self.adapter_cfg, self.adapter_state = None, None
        if tag != "base":
            from .lora import read_adapter

            paths = adapter_paths()
            if tag not in paths:
                raise KeyError(f"adapter tag {tag!r} not in ARCHEXSIM_ADAPTERS ({sorted(paths)})")
            self.adapter_cfg, self.adapter_state = read_adapter(paths[tag])
            model_id = model_id or self.adapter_cfg["base_model"]
        super().__init__(model_id=model_id or "Qwen/Qwen3-VL-2B-Instruct",
                         name=f"dior-adapt:{tag}:{gain:g}", **kw)

    def _key(self):
        c = self.adapter_cfg or {"lora_r": 16, "lora_alpha": 32.0, "blocks": "all"}
        return (self.model_id, c["lora_r"], c["lora_alpha"], c["blocks"])

    def _load(self):
        if self._m is None:
            key = self._key()
            if key not in _SHARED:
                from .lora import add_lora

                self._m = None
                model, proc = Dior._load(self)  # loads base weights into self._m
                add_lora(model, key[1], key[2], key[3])
                _SHARED[key] = (model, proc)
            self._m = _SHARED[key]
        return self._m

    def _activate(self):
        from .lora import load_adapter_state, set_gain

        model, _ = self._load()
        if self.adapter_state is None:
            set_gain(model, 0.0)
        else:
            load_adapter_state(model, self.adapter_state)
            set_gain(model, self.gain)

    def _embed(self, imgs, texts):
        self._activate()
        return super()._embed(imgs, texts)

    def unload(self) -> None:  # keep the shared model; drop only this method's handle
        self._m = None


def parse_name(name: str) -> DiorAdapted:
    _, tag, gain = name.split(":")
    return DiorAdapted(tag, float(gain))


def clear_shared() -> None:
    _SHARED.clear()
