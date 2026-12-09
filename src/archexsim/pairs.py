"""Pair metadata record and its append-only jsonl store.

One record = one (anchor, edited image) pair, including null edits. Every
field needed to reproduce or audit the pair is kept: aspect, instruction,
editor and model version, seed, date, anchor source and license, mask, QC and
baseline scores, and the usage restriction that comes from the editor's terms.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from .imageutils import sha256_image

SCHEMA_VERSION = 1


@dataclass
class PairRecord:
    anchor_id: str
    aspect: str
    instruction: str
    editor: str
    model_id: str
    edited_path: str
    anchor_path: str = ""
    anchor_source_url: str = ""
    anchor_license: str = "unknown"
    anchor_author: str = ""
    building_id: str = ""
    is_null_edit: bool = False
    model_version: str = ""
    seed: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    mask_path: str | None = None
    mask_composited: bool = False
    # "eval_only": outputs of an API whose terms forbid training other models on them.
    usage_restriction: str = "none"
    edited_sha256: str = ""
    qc: dict[str, Any] = field(default_factory=dict)  # e.g. lpips_outside_mask, mllm judges
    scores: dict[str, Any] = field(default_factory=dict)  # baseline scorer outputs
    status: str = "draft"  # draft | accepted | rejected
    notes: str = ""
    pair_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


class PairStore:
    """Append-only jsonl. Updates append a new line; the last line per pair_id wins."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / "pairs.jsonl"
        self.edits_dir = self.data_dir / "edits"

    def save_image(self, img: Image.Image, name: str) -> tuple[str, str]:
        self.edits_dir.mkdir(parents=True, exist_ok=True)
        rel = Path("edits") / name
        img.save(self.data_dir / rel)
        return str(rel), sha256_image(img)

    def append(self, rec: PairRecord) -> PairRecord:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(rec.to_json() + "\n")
        return rec

    def all(self) -> list[PairRecord]:
        if not self.path.exists():
            return []
        latest: dict[str, dict] = {}
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    d = json.loads(line)
                    latest[d["pair_id"]] = d
        known = PairRecord.__dataclass_fields__
        return [PairRecord(**{k: v for k, v in d.items() if k in known}) for d in latest.values()]

    def get(self, pair_id: str) -> PairRecord:
        for r in self.all():
            if r.pair_id == pair_id:
                return r
        raise KeyError(pair_id)

    def update(self, pair_id: str, **changes: Any) -> PairRecord:
        rec = self.get(pair_id)
        for k, v in changes.items():
            setattr(rec, k, v)
        return self.append(rec)

    def load(self, rel_path: str) -> Image.Image:
        return Image.open(self.data_dir / rel_path).convert("RGB")
