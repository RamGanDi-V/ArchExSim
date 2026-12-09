"""Automatic quality checks for an edited pair.

1. ``lpips_outside_mask``: how much changed where no change was asked for
   (needs a mask; lower is better).
2. MLLM judges: two different MLLMs (via OpenRouter chat) answer, as JSON,
   whether the requested aspect changed and whether anything else changed.
   Judge model ids come from ``ARCHEXSIM_QC_JUDGES`` (comma separated) so the
   choice is recorded and can change without code edits.

Thresholds and the accept rule are deliberately not hard-coded yet; the
evaluation-set procedure decides them.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import requests
from PIL import Image

from .imageutils import to_data_url

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

JUDGE_PROMPT = """You are checking a controlled edit of a building facade photo.
Image 1 is the original. Image 2 is the edited version.
Requested change (aspect: {aspect}): "{instruction}"

Answer only with JSON:
{{"requested_change_done": true/false,
  "other_changes": ["short description", ...],
  "other_changes_severity": 0-3,
  "changed_aspects": ["position"|"size"|"count"|"shape"|"roof"|"material"|"lighting"|"viewpoint", ...],
  "image_quality_ok": true/false,
  "comment": "one sentence"}}
For a null edit, requested_change_done means "the image is unchanged".
changed_aspects lists every facade aspect that differs between the images, including the
requested one (empty list if nothing changed)."""


def judge_models() -> list[str]:
    raw = os.environ.get("ARCHEXSIM_QC_JUDGES", "")
    return [m.strip() for m in raw.split(",") if m.strip()]


def mllm_judge(model: str, anchor: Image.Image, edited: Image.Image, aspect: str,
               instruction: str, timeout: int = 120) -> dict[str, Any]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        return {"error": "OPENROUTER_API_KEY not set"}
    content = [
        {"type": "text", "text": JUDGE_PROMPT.format(aspect=aspect, instruction=instruction)},
        {"type": "image_url", "image_url": {"url": to_data_url(anchor, "JPEG")}},
        {"type": "image_url", "image_url": {"url": to_data_url(edited, "JPEG")}},
    ]
    r = requests.post(
        CHAT_URL,
        headers={"Authorization": f"Bearer {key}", "X-Title": "ArchExSim workbench QC"},
        json={"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0},
        timeout=timeout,
    )
    if r.status_code != 200:
        return {"error": f"{r.status_code}: {r.text[:300]}"}
    text = r.json()["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"error": "no JSON", "raw": text[:300]}
    except json.JSONDecodeError:
        return {"error": "bad JSON", "raw": text[:300]}


def run_qc(anchor: Image.Image, edited: Image.Image, aspect: str, instruction: str,
           mask: Image.Image | None = None, use_judges: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        from .scorers.lpips_scorer import lpips_distance

        out["lpips_full"] = lpips_distance(anchor, edited)
        if mask is not None:
            out["lpips_outside_mask"] = lpips_distance(anchor, edited, outside_mask=mask)
    except ImportError:
        out["lpips"] = "not installed"
    if use_judges:
        out["judges"] = {m: mllm_judge(m, anchor, edited, aspect, instruction)
                         for m in judge_models()} or "ARCHEXSIM_QC_JUDGES not set"
    return out
