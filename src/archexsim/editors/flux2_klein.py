"""FLUX.2 [klein] 4B (Apache-2.0) image editing, run on a GPU (e.g. Colab Pro+).

Only the 4B model is Apache-2.0; the 9B model is under a non-commercial
license, so it is not offered here. Needs a recent ``diffusers`` (see
``pip install -e .[flux]``) and about 13 GB VRAM with CPU offload.

FLUX.2 klein has no inpainting mask input in this wrapper; when a mask is
given, the workbench composites the edit back onto the anchor outside the
mask (``mask_composited=True`` in the pair record).
"""

from __future__ import annotations

from typing import Any

from .base import EditResult, Editor

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"


class Flux2KleinEditor(Editor):
    name = "flux2-klein-4b"
    terms_note = "Open weights (Apache-2.0), GPU needed. Outputs may be used for training."

    def __init__(self, model_id: str = MODEL_ID, steps: int = 4, guidance: float = 1.0):
        self.model_id = model_id
        self.steps = steps
        self.guidance = guidance
        self._pipe = None

    def available(self) -> tuple[bool, str]:
        try:
            import torch
            import diffusers  # noqa: F401
        except ImportError:
            return False, "Install extras: pip install -e '.[flux]'"
        if not torch.cuda.is_available():
            return False, "No CUDA GPU. Run on Colab (GPU runtime)."
        return True, ""

    def _load(self):
        if self._pipe is None:
            import torch
            from diffusers import DiffusionPipeline

            pipe = DiffusionPipeline.from_pretrained(self.model_id, dtype=torch.bfloat16)
            vram = torch.cuda.get_device_properties(0).total_memory / 2**30
            if vram >= 22:  # A100 / L4: everything fits on the GPU, no CPU RAM churn
                pipe.to("cuda")
            else:  # smaller GPUs: offload (needs ~20 GB system RAM; a T4 runtime with 12 GB is killed)
                pipe.enable_model_cpu_offload()
            self._pipe = pipe
        return self._pipe

    def edit(self, image, instruction, mask=None, seed=None, **kwargs: Any) -> EditResult:
        ok, why = self.available()
        if not ok:
            raise RuntimeError(why)
        import diffusers
        import torch

        pipe = self._load()
        seed = 0 if seed is None else int(seed)
        # Keep the anchor's aspect ratio, snap to multiples of 16.
        w, h = image.size
        scale = kwargs.get("long_side", 1024) / max(w, h)
        width, height = (max(16, int(w * scale) // 16 * 16), max(16, int(h * scale) // 16 * 16))
        out = pipe(
            prompt=instruction,
            image=image.convert("RGB"),
            height=height,
            width=width,
            guidance_scale=self.guidance,
            num_inference_steps=self.steps,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
        return EditResult(
            image=out.convert("RGB"),
            model_id=self.model_id,
            model_version=f"diffusers {diffusers.__version__}",
            seed=seed,
            params={"steps": self.steps, "guidance": self.guidance, "size": [width, height]},
            usage_restriction="none",
        )
