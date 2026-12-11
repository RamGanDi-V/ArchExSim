"""Edit-pair check: recolour only the door (top OWLv2 door box) of each photo, then ask
(1) does DIOR sim(A, B | c) drop more for "the entrance door" than for "the windows"?
(2) do the occlusion and attention highlights on B land on the edited region (lift)?

    python scripts/exp_highlight_edit.py --images scripts/highlight_pointing_images.csv \
        --img-dir img --gt out/gt_owl.json --out out_edit [--n 20] [--grid 4]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CRIT = {"door": "the entrance door", "window": "the windows"}


def recolour(img: Image.Image, box) -> tuple[Image.Image, Image.Image]:
    W, H = img.size
    x1, y1, x2, y2 = int(box[0] * W), int(box[1] * H), int(np.ceil(box[2] * W)), int(np.ceil(box[3] * H))
    hsv = np.asarray(img.convert("HSV")).copy()
    reg = hsv[y1:y2, x1:x2]
    reg[..., 0] = (reg[..., 0].astype(int) + 128) % 256          # opposite hue
    reg[..., 1] = np.maximum(reg[..., 1], 150)                     # saturated
    reg[..., 2] = np.clip(reg[..., 2].astype(int) + 60, 0, 255)    # lighter
    hsv[y1:y2, x1:x2] = reg
    out = Image.fromarray(hsv, "HSV").convert("RGB")
    mask = Image.new("L", img.size, 0)
    mask.paste(255, (x1, y1, x2, y2))
    return out, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--grid", type=int, default=4)
    a = p.parse_args()
    import os

    os.environ.setdefault("ARCHEXSIM_LAB_DIR", str(Path(a.out) / "lab"))
    from archexsim.lab import compare, explain

    gt = json.load(open(a.gt))
    out = Path(a.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    lab = compare.Lab(keep_loaded=True)
    m = lab.method("dior-q3-2b")
    rows = []
    done = set()
    if (out / "rows.csv").exists():
        old = pd.read_csv(out / "rows.csv")
        rows, done = old.to_dict("records"), set(old.image)
    shorts = [s for s in pd.read_csv(a.images).short if gt.get(s, {}).get("door")][: a.n]
    for s in shorts:
        if s in done:
            continue
        A = Image.open(Path(a.img_dir) / f"{s}.jpg").convert("RGB")
        box = max(gt[s]["door"], key=lambda b: b[4])
        B, mask = recolour(A, box)
        B.save(out / "pairs" / f"{s}_B.jpg", quality=92)
        ia, ib = compare.image_id(A), compare.image_id(B)
        conds = {compare.cond_id(c): c for c in CRIT.values()}
        m.set_inputs({ia: A, ib: B}, conds)
        m.prepare({(i, c) for i in (ia, ib) for c in conds})
        sims = {k: m.sim(ia, ib, compare.cond_id(c)) for k, c in CRIT.items()}
        occ_signed, base = explain.occlusion(m, B, A, CRIT["door"], a.grid, signed=True)
        occ = np.clip(-occ_signed, 0, None)  # cells whose blurring makes B closer to A = where B differs
        att = explain.dior_attention(m, B, CRIT["door"], "late", "last", True)
        att_plain = explain.dior_attention(m, B, CRIT["door"], "late", "last", False)
        np.savez_compressed(out / "pairs" / f"{s}_maps.npz", occ=occ_signed, att=att, att_plain=att_plain)
        row = {"image": s, "sim_door": sims["door"], "sim_window": sims["window"],
               "drop_door": 1 - sims["door"], "drop_window": 1 - sims["window"]}
        for name, h in (("occlusion", occ), ("attention", att), ("attention_plain", att_plain)):
            mo = explain.mask_overlap(h, mask)
            row[f"lift_{name}"], row[f"share_{name}"] = mo["lift"], mo["share_in_mask"]
        row["mask_area"] = explain.mask_overlap(np.ones((4, 4)), mask)["mask_area"]
        rows.append(row)
        pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
        print(s, {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k != "image"}, flush=True)
    df = pd.DataFrame(rows)
    summ = {"n": len(df),
            "door_drop_gt_window_drop": float((df.drop_door > df.drop_window).mean()),
            "median_drop_door": float(df.drop_door.median()), "median_drop_window": float(df.drop_window.median()),
            **{f"median_lift_{k}": float(df[f"lift_{k}"].median()) for k in ("occlusion", "attention", "attention_plain")},
            **{f"lift_gt1_{k}": float((df[f"lift_{k}"] > 1).mean()) for k in ("occlusion", "attention", "attention_plain")},
            "median_mask_area": float(df.mask_area.median())}
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
