"""Quick check that torch sees the GPU and the baseline scorers run on it.

Writes results.json to ARCHEXSIM_RESULT_DIR when that is set (Colab runner).
"""

import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

info = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    "scores": {},
}
print(info)

from archexsim.scorers import get_scorer  # noqa: E402

a = Image.new("RGB", (512, 512), (180, 120, 90))
b = Image.new("RGB", (512, 512), (170, 125, 95))

for name in ("clip", "dinov2", "lpips"):
    try:
        s = get_scorer(name)
        t = time.time()
        r = s.score(a, b, "the arrangement of the windows")
        info["scores"][name] = {"score": r.score, "seconds": round(time.time() - t, 2)}
        print(f"{name}: {r} ({time.time() - t:.2f}s)")
    except Exception as e:  # report and keep going
        info["scores"][name] = {"error": f"{type(e).__name__}: {e}"}
        print(f"{name}: FAILED {type(e).__name__}: {e}")

if torch.cuda.is_available():
    info["max_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(f"max VRAM allocated: {info['max_vram_mib']} MiB")

out = os.environ.get("ARCHEXSIM_RESULT_DIR")
if out:
    Path(out, "results.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
