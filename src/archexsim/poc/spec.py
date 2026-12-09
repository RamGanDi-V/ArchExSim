"""Edit specs and condition sentences for the PoC.

One ``EditSpec`` = one anchor x one aspect: which element to change, the edit
instruction, and four condition sentences (L0-L3) that describe the anchor's
*original* feature that the edit removes or alters. The condition is written
about image A (the reference), never about the edited result.

Specs are drafted by an MLLM through OpenRouter (outputs are text about the
anchor; recorded as ``usage_restriction="eval_only"``), then reviewed by a
person before any edit runs. Every human change is kept (``reviewed_by``,
``edited_fields``) so the share of corrected sentences can be reported.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests
from PIL import Image

from ..aspects import ASPECTS, KEEP_REST
from ..imageutils import to_data_url
from . import LEVELS, POC_ASPECTS

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

LEVEL_RULES = {
    "L0": "only the name of the element or element group, no attributes (e.g. 'the windows').",
    "L1": "the relation between parts (arrangement, grouping, alignment, separation), "
          "no shapes, numbers or proportions.",
    "L2": "the L1 relation plus form, orientation, proportion or rhythm, still no exact counts "
          "or positions.",
    "L3": "the L2 description plus exact counts, positions and element shapes, so that it "
          "describes this one facade's configuration.",
}

SPEC_PROMPT = """You prepare a controlled-edit test for building facade photos.
For the photo, propose ONE edit for EACH aspect below. Each edit must change only that
aspect of one clearly visible element group, strongly enough to be seen at full-image
scale, and must be physically plausible.

Aspects:
{aspects}

For each aspect also write four condition sentences that describe the ORIGINAL
feature in this photo that the edit will change (not the edited result):
{levels}
Use neutral, observable vocabulary. Do not judge originality, value, style quality or
legal protection. Do not use the words "expression" or "protected". English only.

Answer only with JSON:
{{"facade_viewpoint": "frontal|oblique|other",
  "specs": [{{"aspect": "<aspect key>", "target": "<element group>",
             "instruction": "<edit instruction, imperative, one sentence>",
             "conditions": {{"L0": "...", "L1": "...", "L2": "...", "L3": "..."}},
             "feasible": true/false, "why_not": ""}}, ...]}}"""


@dataclass
class EditSpec:
    anchor_id: str
    aspect: str
    target: str
    instruction: str
    conditions: dict[str, str]
    feasible: bool = True
    why_not: str = ""
    viewpoint: str = ""
    drafted_by: str = ""
    reviewed_by: str = ""  # "" = not reviewed yet
    edited_fields: list[str] = field(default_factory=list)
    usage_restriction: str = "eval_only"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def spec_id(self) -> str:
        return f"{self.anchor_id}__{self.aspect}"

    def full_instruction(self) -> str:
        """Instruction sent to the editor: the spec's instruction + the keep-the-rest clause."""
        text = self.instruction.strip()
        return text if KEEP_REST.strip() in text else text + KEEP_REST

    def problems(self) -> list[str]:
        out = []
        if self.aspect not in POC_ASPECTS and self.aspect != "roof":
            out.append(f"unknown aspect {self.aspect!r}")
        for lv in LEVELS:
            if not self.conditions.get(lv, "").strip():
                out.append(f"missing condition {lv}")
        if not self.instruction.strip():
            out.append("empty instruction")
        banned = re.compile(r"\b(expression|protected|protectable|original(ity)?)\b", re.I)
        for lv, c in self.conditions.items():
            if banned.search(c):
                out.append(f"{lv} uses a judging word: {c!r}")
        # L3 should carry more words than L1 (rough information-content check)
        c = self.conditions
        if c.get("L1") and c.get("L3") and len(c["L3"].split()) <= len(c["L1"].split()):
            out.append("L3 is not longer than L1")
        return out


def null_spec(anchor_id: str) -> EditSpec:
    return EditSpec(anchor_id=anchor_id, aspect="null", target="", conditions={},
                    instruction=ASPECTS["null"].template, drafted_by="template",
                    reviewed_by="template", usage_restriction="none")


def build_prompt(aspects: Iterable[str] = POC_ASPECTS) -> str:
    a = "\n".join(f"- {k}: {ASPECTS[k].description}" for k in aspects)
    lv = "\n".join(f"- {k}: {v}" for k, v in LEVEL_RULES.items())
    return SPEC_PROMPT.format(aspects=a, levels=lv)


def parse_specs(text: str, anchor_id: str, model: str,
                aspects: Iterable[str] = POC_ASPECTS) -> list[EditSpec]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in MLLM answer: {text[:200]!r}")
    d = json.loads(m.group(0))
    want = list(aspects)
    out = []
    for s in d.get("specs", []):
        if s.get("aspect") not in want:
            continue
        out.append(EditSpec(
            anchor_id=anchor_id, aspect=s["aspect"], target=s.get("target", ""),
            instruction=s.get("instruction", ""),
            conditions={lv: s.get("conditions", {}).get(lv, "") for lv in LEVELS},
            feasible=bool(s.get("feasible", True)), why_not=s.get("why_not", ""),
            viewpoint=d.get("facade_viewpoint", ""), drafted_by=model,
        ))
    missing = set(want) - {s.aspect for s in out}
    if missing:
        raise ValueError(f"MLLM answer lacks aspects: {sorted(missing)}")
    return out


def draft_specs(anchor_img: Image.Image, anchor_id: str, model: str,
                aspects: Iterable[str] = POC_ASPECTS, timeout: int = 180) -> list[EditSpec]:
    """Ask an MLLM (OpenRouter) to draft specs for one anchor. Key from env only."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (use .env or Colab Secrets).")
    aspects = list(aspects)
    content = [
        {"type": "text", "text": build_prompt(aspects)},
        {"type": "image_url", "image_url": {"url": to_data_url(anchor_img, "JPEG")}},
    ]
    r = requests.post(
        CHAT_URL,
        headers={"Authorization": f"Bearer {key}", "X-Title": "ArchExSim PoC specs"},
        json={"model": model, "messages": [{"role": "user", "content": content}],
              "temperature": 0},
        timeout=timeout,
    )
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter error {r.status_code}: {r.text[:300]}")
    text = r.json()["choices"][0]["message"]["content"] or ""
    return parse_specs(text, anchor_id, model, aspects)


class SpecStore:
    """``specs.jsonl``: append-only, the last line per spec_id wins (like PairStore)."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, specs: Iterable[EditSpec]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for s in specs:
                f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")

    def all(self) -> dict[str, EditSpec]:
        out: dict[str, EditSpec] = {}
        if not self.path.exists():
            return out
        known = EditSpec.__dataclass_fields__
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d: dict[str, Any] = json.loads(line)
                s = EditSpec(**{k: v for k, v in d.items() if k in known})
                out[s.spec_id] = s
        return out

    def review(self, spec_id: str, reviewer: str, **changes: Any) -> EditSpec:
        """Record a human review; ``changes`` may replace instruction/target/conditions."""
        s = self.all()[spec_id]
        for k, v in changes.items():
            if k == "conditions":
                for lv, text in v.items():
                    if s.conditions.get(lv) != text:
                        s.edited_fields.append(f"conditions.{lv}")
                        s.conditions[lv] = text
            elif getattr(s, k) != v:
                s.edited_fields.append(k)
                setattr(s, k, v)
        s.reviewed_by = reviewer
        self.append([s])
        return s
