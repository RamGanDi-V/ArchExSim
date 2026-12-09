"""Self-contained demo of the survey (no real data): synthetic facades + sample block.

python -m archexsim.survey.demo                 # build into ./survey_demo and serve on :8000
python -m archexsim.survey.demo --no-serve      # only build

The images are simple drawings made here (no third-party content), so the demo
can be shown to anyone. The demo block is short (8 triplets + 3 sentinels +
3 repeats); a real block has 40 + 3 + 3 = 46 screens.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw

W, H = 1024, 768

MATERIALS = {"brick": (164, 74, 56), "concrete": (170, 170, 165), "timber": (150, 106, 62),
             "white render": (236, 232, 222)}


@dataclass(frozen=True)
class Facade:
    storeys: int = 3
    cols: int = 4
    window: str = "rect"        # rect | arched | round
    win_w: float = 0.5          # window width relative to bay
    roof: str = "flat"          # flat | gable | shed
    material: str = "brick"
    layout: str = "regular"     # regular | offset


ASPECTS = {
    # aspect: (how to edit, condition sentences L1..L3)
    "opening_shape": (lambda f, r: replace(f, window=r.choice([w for w in ("rect", "arched", "round") if w != f.window])),
                      ["the character of the openings",
                       "the shape of the windows",
                       "the outline of each window: rectangular, arched or circular"]),
    "roof": (lambda f, r: replace(f, roof=r.choice([x for x in ("flat", "gable", "shed") if x != f.roof])),
             ["the silhouette of the building",
              "the roof form",
              "whether the roof is flat, pitched on two sides, or sloped on one side"]),
    "material": (lambda f, r: replace(f, material=r.choice([m for m in MATERIALS if m != f.material])),
                 ["the overall appearance of the surfaces",
                  "the facade material",
                  "the material and colour of the wall surface around the windows"]),
    "count": (lambda f, r: replace(f, cols=f.cols + r.choice([-1, 1]) if 3 <= f.cols <= 5 else 4),
              ["the rhythm of the facade",
               "the number of window bays",
               "how many windows are placed side by side on each floor"]),
    "layout": (lambda f, r: replace(f, layout="offset" if f.layout == "regular" else "regular"),
               ["the composition of the facade",
                "the arrangement of the windows",
                "whether the windows of different floors are vertically aligned or shifted"]),
    "proportion": (lambda f, r: replace(f, win_w=0.32 if f.win_w > 0.4 else 0.6),
                   ["the proportions of the facade elements",
                    "the width of the windows relative to the wall",
                    "how wide each window is compared with the wall between windows"]),
}


def draw(f: Facade) -> Image.Image:
    img = Image.new("RGB", (W, H), (205, 222, 236))
    d = ImageDraw.Draw(img)
    ground = H - 90
    d.rectangle([0, ground, W, H], fill=(120, 128, 110))
    x0, x1 = 170, W - 170
    storey_h = 150
    top = ground - f.storeys * storey_h
    wall = MATERIALS[f.material]
    d.rectangle([x0, top, x1, ground], fill=wall, outline=(60, 60, 60), width=3)
    if f.material == "brick":
        for y in range(top + 12, ground, 16):
            d.line([x0, y, x1, y], fill=(140, 62, 48), width=1)
    elif f.material == "timber":
        for x in range(x0 + 14, x1, 18):
            d.line([x, top, x, ground], fill=(122, 86, 50), width=2)
    elif f.material == "concrete":
        for y in range(top + storey_h, ground, storey_h):
            d.line([x0, y, x1, y], fill=(140, 140, 135), width=3)
    # roof
    if f.roof == "gable":
        d.polygon([(x0 - 25, top), ((x0 + x1) / 2, top - 150), (x1 + 25, top)], fill=(90, 60, 55), outline=(50, 40, 40))
    elif f.roof == "shed":
        d.polygon([(x0 - 20, top), (x0 - 20, top - 120), (x1 + 20, top - 20), (x1 + 20, top)], fill=(85, 85, 90))
    else:
        d.rectangle([x0 - 10, top - 18, x1 + 10, top], fill=(80, 80, 80))
    # windows
    bay = (x1 - x0) / f.cols
    ww = bay * f.win_w
    wh = storey_h * 0.55
    glass, frame = (70, 100, 130), (245, 245, 240)
    for s in range(f.storeys):
        y_top = top + s * storey_h + storey_h * 0.22
        shift = (bay * 0.22 if (f.layout == "offset" and s % 2) else 0)
        for c in range(f.cols):
            cx = x0 + bay * (c + 0.5) + shift
            if s == f.storeys - 1 and c == f.cols // 2:
                d.rectangle([cx - ww / 2, y_top, cx + ww / 2, ground], fill=(60, 45, 35), outline=frame, width=4)
                continue
            box = [cx - ww / 2, y_top, cx + ww / 2, y_top + wh]
            if f.window == "round":
                r = min(ww, wh) / 2
                cy = y_top + wh / 2
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=glass, outline=frame, width=4)
            elif f.window == "arched":
                ar = min(ww / 2, wh * 0.45)  # arch rise
                d.rectangle([box[0], box[1] + ar, box[2], box[3]], fill=glass, outline=frame, width=4)
                d.chord([box[0], box[1], box[2], box[1] + 2 * ar], 180, 360, fill=glass, outline=frame, width=4)
            else:
                d.rectangle(box, fill=glass, outline=frame, width=4)
    return img


def build(out: Path, seed: int = 7, n_main: int = 8) -> Path:
    rng = random.Random(seed)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (out / "blocks").mkdir(exist_ok=True)
    saved: dict[Facade, str] = {}

    def save(f: Facade) -> str:
        if f not in saved:
            rel = f"img/f_{len(saved):03d}.webp"
            (img_dir / "img").mkdir(exist_ok=True)
            draw(f).save(img_dir / rel, "WEBP", quality=90)
            saved[f] = rel
        return saved[f]

    def anchor() -> Facade:
        return Facade(storeys=rng.choice([2, 3]), cols=rng.choice([3, 4, 5]),
                      window=rng.choice(["rect", "arched", "round"]), win_w=rng.choice([0.45, 0.5]),
                      roof=rng.choice(["flat", "gable", "shed"]), material=rng.choice(list(MATERIALS)),
                      layout="regular")

    def cond(cid, aspect, level, role, expected):
        return {"cond_id": cid, "text": ASPECTS[aspect][1][level - 1], "aspect": aspect,
                "level": f"L{level}", "role": role, "expected": expected}

    def triplet(item_id: str, typ: str = "main") -> dict:
        a = anchor()
        x, y = rng.sample(list(ASPECTS), 2)
        ex, ey = ASPECTS[x][0](a, rng), ASPECTS[y][0](a, rng)
        lx = rng.choice([1, 2])
        return {"item_id": item_id, "type": typ, "ref": save(a), "cand": [save(ex), save(ey)],
                "conditions": [cond("C1", x, lx + 1, "target", 1),       # cand 0 changed x -> cand 1 is closer
                               cond("C2", y, 2, "preserved", 0),          # cand 1 changed y -> cand 0 is closer
                               cond("C3", x, lx, "target", 1)],           # same aspect, other specificity level
                "meta": {"edited_aspects": [x, y]}}

    def sentinel(item_id: str) -> dict:
        a = anchor()
        x = rng.choice(list(ASPECTS))
        e = ASPECTS[x][0](a, rng)
        k = rng.randint(0, 1)
        cand = [save(e), save(a)] if k else [save(a), save(e)]
        others = rng.sample([s for s in ASPECTS if s != x], 2)
        return {"item_id": item_id, "type": "sentinel", "ref": save(a), "cand": cand,
                "conditions": [cond("C1", x, 2, "target", k), cond("C2", others[0], 2, "preserved", k),
                               cond("C3", others[1], 1, "preserved", k)]}

    mains = [triplet(f"T{n:04d}") for n in range(1, n_main + 1)]
    sents = [sentinel(f"S{n:02d}") for n in range(1, 4)]
    reps = [{"item_id": m["item_id"], "type": "repeat"} for m in rng.sample(mains, 3)]
    block = {"block_id": "DEMO", "version": "demo-1", "items": mains + sents + reps}
    (out / "blocks" / "DEMO.json").write_text(json.dumps(block, indent=1), encoding="utf-8")

    prac = [triplet("P01", "practice"), sentinel("P02") | {"type": "practice"}]
    (out / "practice.json").write_text(json.dumps({"items": prac}, indent=1), encoding="utf-8")

    (out / "consent.md").write_text(CONSENT, encoding="utf-8")
    cfg = {
        "title": "Facade similarity study (DEMO)",
        "blocks_dir": "blocks", "images_dir": "images", "db_path": "responses/demo.db",
        "practice_path": "practice.json", "consent_version": "demo", "consent_file": "consent.md",
        "completion_code": "DEMO-0000", "min_repeat_gap": 4,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out / "config.json"


CONSENT = """# Facade similarity study

**DEMO VERSION. No real study is running and nothing you enter here is used for research.**

## Purpose
We study how architects judge the similarity of building facades with respect to a specific aspect, such as the roof form or the arrangement of the windows. Your judgments help us check an evaluation set for computer methods that compare facade images.

## What you will do
Each screen shows a **reference** facade in the middle and two candidates, **A** and **B**. Below the images are three short sentences, each naming one aspect. For each sentence, choose which candidate is more similar to the reference in that aspect, or choose **Can't tell**. After two practice screens there are 46 screens, about 20-25 minutes in total. You cannot go back to a previous screen; your first impression is what we need.

## Voluntary participation
Taking part is voluntary. You can stop at any time by closing the page; unfinished sessions are marked as incomplete.

## What is stored
- Your choices, the time spent on each screen, the screen order and image placement.
- Optional: your role and a range of years of experience (you may choose "Prefer not to answer").
- Start and end time (rounded to the minute) and a rough window size (small / medium / large).

**Not stored:** your name, e-mail, IP address, browser identification or any free text. Answers are linked only to a random session ID and cannot be traced back to you, so they cannot be withdrawn after submission.

## Storage and publication
Data are stored on a server in the EU [to fill in: e.g. LRZ, Germany] for [to fill in] years. Only per-item vote counts and random session IDs will be published.

## Contact and ethics approval
[Researcher name, institution, e-mail] · Ethics approval: [committee, number, date]
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="survey_demo")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-serve", action="store_true")
    a = p.parse_args()
    cfg_path = build(Path(a.out))
    print(f"demo built: {cfg_path}")
    if not a.no_serve:
        import uvicorn

        from .app import create_app
        from .config import SurveyConfig

        print(f"open http://{a.host}:{a.port}  (admin: /admin/status, user 'admin', "
              "password from ARCHEXSIM_SURVEY_ADMIN_PASSWORD)")
        uvicorn.run(create_app(SurveyConfig.load(cfg_path)), host=a.host, port=a.port,
                    access_log=False, server_header=False)


if __name__ == "__main__":
    main()
