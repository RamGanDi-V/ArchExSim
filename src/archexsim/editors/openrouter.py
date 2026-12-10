"""Image editing through the OpenRouter Image API (e.g. Nano Banana).

Uses ``POST https://openrouter.ai/api/v1/images`` with the anchor as an
``input_references`` entry. If a mask is given it is sent as ``markup`` (a
transparent overlay marking the editable region); not every model honors it,
so the workbench can also composite the result back onto the anchor outside
the mask.

Terms: Google's generative AI terms forbid using outputs to develop competing
models, so every output from this editor is recorded as
``usage_restriction="eval_only"``. Use it for the evaluation set only, never as
encoder training data.
"""

from __future__ import annotations

import os
from typing import Any

import requests
from PIL import Image

from ..imageutils import from_b64, mask_overlay, to_data_url
from .base import EditResult, Editor

API_URL = "https://openrouter.ai/api/v1/images"
# Ratios the Google providers accept (OpenRouter error message, 2026-12-09); "auto" is rejected.
ASPECT_RATIOS = ("1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3", "4:5", "5:4", "8:1",
                 "9:16", "16:9", "21:9")


def nearest_aspect_ratio(size: tuple[int, int]) -> str:
    import math

    r = size[0] / size[1]
    return min(ASPECT_RATIOS, key=lambda a: abs(math.log(r * int(a.split(":")[1]) / int(a.split(":")[0]))))


class OpenRouterEditor(Editor):
    name = "openrouter"
    terms_note = "API (paid). Outputs are evaluation-only: never use them as training data."

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: int = 180):
        self.model = model or os.environ.get(
            "ARCHEXSIM_OPENROUTER_EDIT_MODEL", "google/gemini-nano-banana-3"
        )
        self._api_key = api_key
        self.timeout = timeout

    @property
    def api_key(self) -> str | None:
        return self._api_key or os.environ.get("OPENROUTER_API_KEY")

    def available(self) -> tuple[bool, str]:
        if not self.api_key:
            return False, "OPENROUTER_API_KEY is not set (use .env or Colab Secrets)."
        return True, ""

    def build_payload(
        self, image: Image.Image, instruction: str, mask: Image.Image | None, seed: int | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": instruction,
            "input_references": [{"type": "image_url", "image_url": {"url": to_data_url(image)}}],
            "n": 1,
            "output_format": "png",
            "response_format": "b64_json",
            "aspect_ratio": kwargs.get("aspect_ratio") or nearest_aspect_ratio(image.size),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if mask is not None:
            payload["markup"] = to_data_url(mask_overlay(mask, image.size))
        if kwargs.get("resolution"):
            payload["resolution"] = kwargs["resolution"]
        return payload

    def edit(self, image, instruction, mask=None, seed=None, **kwargs) -> EditResult:
        ok, why = self.available()
        if not ok:
            raise RuntimeError(why)
        payload = self.build_payload(image, instruction, mask, seed, **kwargs)
        r = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "ArchExSim workbench",
            },
            json=payload,
            timeout=self.timeout,
        )
        if r.status_code != 200:
            raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:500]}")
        body = r.json()
        item = body["data"][0]
        if "b64_json" in item:
            out = from_b64(item["b64_json"])
        else:
            out = Image.open(requests.get(item["url"], stream=True, timeout=self.timeout).raw)
        return EditResult(
            image=out.convert("RGB"),
            model_id=self.model,
            model_version=str(body.get("model", "")),
            seed=seed,
            params={k: v for k, v in payload.items()
                    if k in ("aspect_ratio", "resolution", "n", "output_format")}
            | {"markup_sent": mask is not None},
            usage_restriction="eval_only",
            raw={"created": body.get("created"), "usage": body.get("usage")},
        )
