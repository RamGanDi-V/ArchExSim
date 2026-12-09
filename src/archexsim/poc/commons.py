"""Anchor candidates from Wikimedia Commons, the image source of GLDv2.

Only files whose license is CC0, public domain or CC BY (no ShareAlike, no
NonCommercial) are kept, matching ``anchors.PUBLIC_OK_LICENSES``. The license,
author and file page travel with every anchor into ``anchors.csv``.

Usage (Colab):
    python -m archexsim.poc.commons --out /content/drive/MyDrive/ArchSim/poc/candidates \
        --category "Facades of buildings in Munich" --category "Facades in Paris" --limit 60

Then look at ``contact_sheet.jpg``, pick 20 (one per building), and run
``python -m archexsim.poc.commons --promote ids.txt --data-dir <DATA_DIR>``.

Wikimedia asks automated clients to send a descriptive User-Agent; set
``ARCHEXSIM_HTTP_UA`` to add your own contact if you run it a lot.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from ..anchors import Anchor, AnchorStore

API = "https://commons.wikimedia.org/w/api.php"
CSV_FIELDS = ["id", "title", "file_page", "license", "author", "width", "height", "local_path",
              "category"]


def ua() -> str:
    return os.environ.get("ARCHEXSIM_HTTP_UA", "ArchExSim/0.1 (research script; python-requests)")


def normalize_license(short: str) -> str | None:
    """Map Commons LicenseShortName to an allowed label, or None if not allowed."""
    s = (short or "").strip()
    low = s.lower()
    if not s or "sa" in re.split(r"[\s\-]+", low) or "nc" in re.split(r"[\s\-]+", low) \
            or "nd" in re.split(r"[\s\-]+", low):
        return None
    if low.startswith("cc0") or low.startswith("cc-zero"):
        return "CC0"
    if low.startswith("public domain") or low == "pd" or low.startswith("pd-"):
        return "PD"
    m = re.match(r"cc[\s\-]by[\s\-]?(\d\.\d)?", low)
    if m:
        return f"CC BY {m.group(1)}" if m.group(1) else "CC BY"
    return None


def strip_html(x: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", x or "")).strip()


@dataclass
class Candidate:
    id: str
    title: str
    file_page: str
    license: str
    author: str
    width: int
    height: int
    local_path: str = ""
    category: str = ""


def _get(params: dict) -> dict:
    params = {"format": "json", "formatversion": 2, **params}
    for attempt in range(4):
        r = requests.get(API, params=params, headers={"User-Agent": ua()}, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 ** attempt)
    r.raise_for_status()
    return {}


def category_files(category: str, limit: int) -> list[str]:
    titles: list[str] = []
    cont: dict = {}
    while len(titles) < limit:
        d = _get({"action": "query", "list": "categorymembers", "cmtype": "file",
                  "cmtitle": f"Category:{category}", "cmlimit": 100, **cont})
        titles += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            break
        cont = d["continue"]
    return titles[:limit]


def file_infos(titles: list[str], thumb_width: int = 1600) -> list[dict]:
    out = []
    for i in range(0, len(titles), 40):
        d = _get({"action": "query", "titles": "|".join(titles[i:i + 40]), "prop": "imageinfo",
                  "iiprop": "url|size|extmetadata|mime", "iiurlwidth": thumb_width})
        out += d.get("query", {}).get("pages", [])
    return out


def collect(categories: list[str], out_dir: Path, limit: int = 60, min_side: int = 1000,
            thumb_width: int = 1600) -> list[Candidate]:
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    cands: list[Candidate] = []
    seen = set()
    for cat in categories:
        for p in file_infos(category_files(cat, limit), thumb_width):
            ii = (p.get("imageinfo") or [{}])[0]
            if not ii or ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            meta = ii.get("extmetadata", {})
            lic = normalize_license(meta.get("LicenseShortName", {}).get("value", ""))
            if lic is None or min(ii.get("width", 0), ii.get("height", 0)) < min_side:
                continue
            cid = f"wc{p['pageid']}"
            if cid in seen:
                continue
            seen.add(cid)
            url = ii.get("thumburl") or ii["url"]
            img = requests.get(url, headers={"User-Agent": ua()}, timeout=120)
            if img.status_code != 200:
                continue
            path = out_dir / "images" / f"{cid}.jpg"
            Image.open(io.BytesIO(img.content)).convert("RGB").save(path, quality=92)
            cands.append(Candidate(
                id=cid, title=p["title"], file_page=ii.get("descriptionurl", ""), license=lic,
                author=strip_html(meta.get("Artist", {}).get("value", "")),
                width=ii["width"], height=ii["height"], local_path=str(path), category=cat))
            time.sleep(0.2)
    with (out_dir / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for c in cands:
            w.writerow(asdict(c))
    contact_sheet(cands, out_dir / "contact_sheet.jpg")
    return cands


def contact_sheet(cands: list[Candidate], path: Path, cell: int = 256, cols: int = 8) -> None:
    if not cands:
        return
    rows = (len(cands) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 18)), "white")
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(cands):
        im = Image.open(c.local_path).convert("RGB")
        im.thumbnail((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * (cell + 18)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + cell + 2), f"{c.id} {c.license}", fill="black")
    sheet.save(path, quality=85)


def promote(candidates_csv: Path, ids: list[str], data_dir: Path) -> list[Anchor]:
    """Copy chosen candidates into the workbench anchor store (anchors.csv + anchors/)."""
    store = AnchorStore(data_dir)
    rows = {r["id"]: r for r in csv.DictReader(Path(candidates_csv).open(encoding="utf-8"))}
    out = []
    for cid in ids:
        r = rows[cid]
        a = Anchor(id=cid, path="", source_url=r["file_page"], license=r["license"],
                   author=r["author"], title=r["title"], building_id=cid)
        out.append(store.add(Image.open(r["local_path"]), a))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, help="candidate folder (images + candidates.csv)")
    ap.add_argument("--category", action="append", default=[], help="Commons category (repeat)")
    ap.add_argument("--limit", type=int, default=60, help="files looked at per category")
    ap.add_argument("--min-side", type=int, default=1000)
    ap.add_argument("--promote", type=Path, help="text file with chosen candidate ids, one per line")
    ap.add_argument("--data-dir", type=Path, help="workbench data dir for --promote")
    a = ap.parse_args()
    if a.promote:
        ids = [x.strip() for x in a.promote.read_text().splitlines() if x.strip()]
        for anc in promote(a.out / "candidates.csv", ids, a.data_dir):
            print("anchor", anc.id, anc.license)
        return
    cands = collect(a.category, a.out, a.limit, a.min_side)
    print(f"{len(cands)} candidates -> {a.out}/contact_sheet.jpg")


if __name__ == "__main__":
    main()
