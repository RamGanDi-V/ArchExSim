"""Interactive lab: compare two facade images criterion by criterion, with a record of every run."""

import os

# transformers >= 5 fetches activation kernels from the Hub ("kernels" package); on Windows that
# fails (no triton, untrusted publisher) and breaks every Qwen method. The built-in kernels are fine.
os.environ.setdefault("USE_HUB_KERNELS", "0")
