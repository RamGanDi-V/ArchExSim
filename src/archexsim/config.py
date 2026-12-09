"""Settings read from environment variables (and a local .env if present).

API keys are only ever read from the environment. They are never written to
pairs.jsonl, logs, or the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    openrouter_api_key: str | None
    openrouter_edit_model: str

    @property
    def anchors_csv(self) -> Path:
        return self.data_dir / "anchors.csv"

    @property
    def edits_dir(self) -> Path:
        return self.data_dir / "edits"

    @property
    def pairs_jsonl(self) -> Path:
        return self.data_dir / "pairs.jsonl"


def get_settings() -> Settings:
    return Settings(
        data_dir=Path(os.environ.get("ARCHEXSIM_DATA_DIR", "./data")).resolve(),
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY") or None,
        openrouter_edit_model=os.environ.get(
            "ARCHEXSIM_OPENROUTER_EDIT_MODEL", "google/gemini-nano-banana-3"
        ),
    )
