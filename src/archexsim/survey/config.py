"""Survey configuration (JSON). See ``survey/config.example.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SurveyConfig:
    title: str
    blocks_dir: Path            # one JSON file per block (see blocks.py)
    images_dir: Path            # item image paths are relative to this folder
    db_path: Path               # SQLite file with sessions and judgments
    consent_version: str
    consent_markdown: str
    practice_path: Path | None = None   # optional JSON with practice screens (shared by all blocks)
    completion_code: str = ""            # shown at the end (e.g. Prolific completion code)
    completion_message: str = "Thank you for taking part. Your answers have been saved and can no longer be changed."
    row_question: str = "In this aspect, which candidate is more similar to the reference?"
    min_repeat_gap: int = 15             # a repeat appears at least this many screens after its original
    roles: list[str] = field(default_factory=lambda: [
        "Practising architect", "Architecture researcher / lecturer", "Architecture student", "Other"])
    experience_bands: list[str] = field(default_factory=lambda: ["0-5 years", "5-15 years", "15+ years"])

    @classmethod
    def load(cls, path: str | Path) -> "SurveyConfig":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        base = path.parent
        for k in ("blocks_dir", "images_dir", "db_path", "practice_path"):
            if raw.get(k):
                p = Path(raw[k])
                raw[k] = p if p.is_absolute() else (base / p).resolve()
        if "consent_file" in raw:
            raw["consent_markdown"] = (base / raw.pop("consent_file")).read_text(encoding="utf-8")
        return cls(**raw)
