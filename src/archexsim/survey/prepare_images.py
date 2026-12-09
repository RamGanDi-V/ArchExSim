"""Normalize survey images: WebP, long side 1024 px, metadata (EXIF etc.) stripped.

python -m archexsim.survey.prepare_images SRC_DIR DST_DIR [--long-side 1024]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def prepare(src: Path, dst: Path, long_side: int = 1024, quality: int = 92) -> None:
    img = Image.open(src)
    img = img.convert("RGB")  # drops alpha and palette; new image carries no EXIF
    w, h = img.size
    s = long_side / max(w, h)
    img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
    clean = Image.new("RGB", img.size)
    clean.paste(img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    clean.save(dst, "WEBP", quality=quality, method=6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--long-side", type=int, default=1024)
    a = p.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    n = 0
    for f in sorted(src.rglob("*")):
        if f.suffix.lower() in EXTS:
            prepare(f, (dst / f.relative_to(src)).with_suffix(".webp"), a.long_side)
            n += 1
    print(f"prepared {n} images -> {dst}")


if __name__ == "__main__":
    main()
