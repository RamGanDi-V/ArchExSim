"""Download the web images of the case-law probe into a private folder.

    python -m archexsim.poc.case_images --probe poc/case_probe.json --case-dir <private dir>

Images listed with ``url`` in the probe file are saved as ``<case-dir>/public/<key>.jpg``
(after the optional ``crop``: left | right | top | bottom half), and every download is
recorded in ``<case-dir>/public/sources.csv`` (key, url, source page, credit, sha256, time).
These are third-party images kept for internal research only: never commit or publish them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image

UA = os.environ.get("ARCHEXSIM_HTTP_UA",
                    "Mozilla/5.0 (research script; ArchExSim case-law probe)")


def crop_half(img: Image.Image, how: str | None) -> Image.Image:
    w, h = img.size
    box = {"left": (0, 0, w // 2, h), "right": (w // 2, 0, w, h),
           "top": (0, 0, w, h // 2), "bottom": (0, h // 2, w, h)}.get(how or "")
    return img.crop(box) if box else img


def public_path(case_dir: Path, key: str) -> Path:
    return Path(case_dir) / "public" / f"{key}.jpg"


def download(probe_file: Path, case_dir: Path, force: bool = False) -> list[str]:
    cfg = json.loads(Path(probe_file).read_text(encoding="utf-8"))
    out_dir = Path(case_dir) / "public"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "sources.csv"
    new_log = not log.exists()
    done, cache = [], {}
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["key", "url", "crop", "source_page", "credit", "sha256", "downloaded_at"])
        for key, spec in cfg["images"].items():
            if "url" not in spec:
                continue
            dst = public_path(case_dir, key)
            if dst.exists() and not force:
                continue
            url = spec["url"]
            if url not in cache:
                r = requests.get(url, headers={"User-Agent": UA,
                                               "Referer": spec.get("source_page", "")}, timeout=60)
                r.raise_for_status()
                cache[url] = r.content
            img = crop_half(Image.open(io.BytesIO(cache[url])).convert("RGB"), spec.get("crop"))
            img.save(dst, quality=92)
            sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            w.writerow([key, url, spec.get("crop", ""), spec.get("source_page", ""),
                        spec.get("credit", ""), sha,
                        datetime.now(timezone.utc).isoformat(timespec="seconds")])
            done.append(key)
            print(f"[case_images] {key} <- {url}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--probe", type=Path, default=Path("poc/case_probe.json"))
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print(f"{len(download(a.probe, a.case_dir, a.force))} images downloaded")


if __name__ == "__main__":
    main()
