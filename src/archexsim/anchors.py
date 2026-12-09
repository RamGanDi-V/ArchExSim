"""Anchor images with their source and license.

Anchors are listed in ``data/anchors.csv`` (see ``data/anchors.example.csv``).
The license travels with every pair made from the anchor, so a later public
release can filter out anything that cannot be shown.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

# Licenses that may be displayed in a public demo / released dataset.
PUBLIC_OK_LICENSES = {"CC0", "CC0 1.0", "PD", "Public Domain", "CC BY", "CC BY 2.0",
                      "CC BY 3.0", "CC BY 4.0", "own"}


@dataclass
class Anchor:
    id: str
    path: str
    source_url: str = ""
    license: str = "unknown"
    author: str = ""
    title: str = ""
    building_id: str = ""

    @property
    def public_ok(self) -> bool:
        return self.license.strip() in PUBLIC_OK_LICENSES

    def to_dict(self) -> dict:
        d = asdict(self)
        d["public_ok"] = self.public_ok
        return d


class AnchorStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.csv_path = self.data_dir / "anchors.csv"
        self.dir = self.data_dir / "anchors"

    def list(self) -> list[Anchor]:
        if not self.csv_path.exists():
            return []
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            return [Anchor(**{k: (v or "") for k, v in row.items() if k in Anchor.__annotations__})
                    for row in csv.DictReader(f)]

    def get(self, anchor_id: str) -> Anchor:
        for a in self.list():
            if a.id == anchor_id:
                return a
        raise KeyError(anchor_id)

    def load_image(self, anchor: Anchor) -> Image.Image:
        p = Path(anchor.path)
        if not p.is_absolute():
            p = self.data_dir / p
        return Image.open(p).convert("RGB")

    def add(self, image: Image.Image, anchor: Anchor) -> Anchor:
        """Save an uploaded image as a new anchor and append it to anchors.csv."""
        if any(a.id == anchor.id for a in self.list()):
            raise ValueError(f"anchor id already exists: {anchor.id}")
        self.dir.mkdir(parents=True, exist_ok=True)
        rel = Path("anchors") / f"{anchor.id}.png"
        image.convert("RGB").save(self.data_dir / rel)
        anchor.path = str(rel)
        new_file = not self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(Anchor.__annotations__))
            if new_file:
                w.writeheader()
            w.writerow(asdict(anchor))
        return anchor
