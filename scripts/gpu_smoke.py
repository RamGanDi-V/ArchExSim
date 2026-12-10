"""Quick check that torch sees the GPU and the baseline scorers run on it."""

import time

import torch
from PIL import Image

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))

from archexsim.scorers import get_scorer  # noqa: E402

a = Image.new("RGB", (512, 512), (180, 120, 90))
b = Image.new("RGB", (512, 512), (170, 125, 95))

for name in ("clip", "dinov2", "lpips"):
    try:
        s = get_scorer(name)
        t = time.time()
        r = s.score(a, b, "the arrangement of the windows")
        print(f"{name}: {r} ({time.time() - t:.2f}s)")
    except Exception as e:  # report and keep going
        print(f"{name}: FAILED {type(e).__name__}: {e}")

if torch.cuda.is_available():
    print(f"max VRAM allocated: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
