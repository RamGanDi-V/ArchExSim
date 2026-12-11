"""Does the lab's highlight point at the part the criterion names?

Small CPU experiment (2026-12-11). Images: CC0 building photos from PD12M (ids in --images CSV,
columns short,url). Ground truth: OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0) boxes for
"a door" and "a window" (roof boxes were checked by eye and dropped: they mostly cover the whole
building). Maps: DIOR on Qwen3-VL-2B attention (all layer/query/contrast settings from one cached
pass per image x prompt), the crop baseline's Qwen3-VL box, and two priors (uniform, centre).

Metrics per (image, criterion): lift = share of map mass inside the GT boxes / GT area (1 = chance);
hit = the map's peak cell lies in a GT box; selectivity = lift on the named part minus lift of the
same map on the other part's boxes.

    python scripts/exp_highlight_pointing.py gt   --images sel.csv --img-dir img --out out
    python scripts/exp_highlight_pointing.py maps --images sel.csv --img-dir img --out out
    python scripts/exp_highlight_pointing.py eval --out out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

CRITERIA = {"door": "the entrance door", "window": "the windows"}
OWL_Q = {"door": "a door", "window": "a window"}


def load(img_dir, s):
    return Image.open(Path(img_dir) / f"{s}.jpg").convert("RGB")


def cmd_gt(a):
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").eval()
    out = {}
    for s in pd.read_csv(a.images).short:
        im = load(a.img_dir, s)
        W, H = im.size
        inp = proc(text=[list(OWL_Q.values())], images=im, return_tensors="pt")
        with torch.no_grad():
            o = model(**inp)
        S = max(W, H)  # OWLv2 pads to a square
        res = proc.post_process_grounded_object_detection(o, threshold=0.0, target_sizes=torch.tensor([[S, S]]))[0]
        rec = {}
        for qi, k in enumerate(OWL_Q):
            sc, bx = res["scores"][res["labels"] == qi], res["boxes"][res["labels"] == qi]
            keep = sc >= max(0.15, 0.3 * float(sc.max())) if len(sc) else sc > 1
            rec[k] = [[max(0, b[0]) / W, max(0, b[1]) / H, min(W, b[2]) / W, min(H, b[3]) / H, float(c)]
                      for b, c in zip(bx[keep].tolist(), sc[keep].tolist())][:30]
        out[s] = rec
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(out, open(Path(a.out) / "gt_owl.json", "w"))


def cmd_maps(a):
    from archexsim.lab import explain
    from archexsim.lab.methods import CropDino, parse_box
    from archexsim.poc.embedders import Dior

    out = Path(a.out)
    (out / "attn").mkdir(parents=True, exist_ok=True)
    dior = Dior(model_id="Qwen/Qwen3-VL-2B-Instruct", name="dior-q3-2b")
    crop = CropDino()
    crop._load = dior._load  # same Qwen3-VL-2B weights for grounding
    boxes = json.load(open(out / "boxes.json")) if (out / "boxes.json").exists() else {}
    for s in pd.read_csv(a.images).short:
        f = out / "attn" / f"{s}.npz"
        im = load(a.img_dir, s)
        if not f.exists():
            arrs = {}
            for k, c in {**CRITERIA, "neutral": explain.NEUTRAL}.items():
                r = explain.dior_attention_raw(dior, im, c)
                arrs[f"{k}_last"], arrs[f"{k}_text"] = r["last"], r["text"]
                arrs["grid"] = np.array(r["grid"])
            np.savez_compressed(f, **arrs)
        if s not in boxes:
            boxes[s] = {k: parse_box(crop._ask(im, c)) for k, c in CRITERIA.items()}
            json.dump(boxes, open(out / "boxes.json", "w"))
        print(s, flush=True)


def gt_mask(boxes, shape):
    h, w = shape
    m = np.zeros((h, w), bool)
    for x1, y1, x2, y2, *_ in boxes:
        m[int(y1 * h):max(int(np.ceil(y2 * h)), int(y1 * h) + 1), int(x1 * w):max(int(np.ceil(x2 * w)), int(x1 * w) + 1)] = True
    return m


def score(heat, mask):
    hm = np.asarray(Image.fromarray(heat.astype(np.float32)).resize(mask.shape[::-1], Image.BILINEAR))
    hm = np.clip(hm, 0, None)
    tot = hm.sum()
    area = mask.mean()
    lift = (hm[mask].sum() / tot) / area if tot > 0 and area > 0 else np.nan
    hit = bool(mask.flat[int(np.argmax(hm))]) if tot > 0 else False
    return lift, hit


def postproc(v, mode, sink=None):
    v = v.copy()
    if mode == "clip95":
        v = np.minimum(v, np.percentile(v, 95))
    elif mode == "sink" and sink is not None:
        v[sink] = 0
    return v


def cmd_eval(a):
    from archexsim.lab import explain

    out = Path(a.out)
    gt = json.load(open(out / "gt_owl.json"))
    boxes = json.load(open(out / "boxes.json"))
    rows = []
    for f in sorted((out / "attn").glob("*.npz")):
        s = f.stem
        z = np.load(f)
        t, gh, gw = z["grid"].tolist()
        res = (gh * 8, gw * 8)
        masks = {k: gt_mask(gt[s][k], res) for k in CRITERIA}
        if s not in boxes or any(m.mean() == 0 for m in masks.values()):
            continue
        # tokens the neutral prompt pours attention into (late layers, top 2%) = artifact/sink tokens
        nl = z["neutral_last"][2 * z["neutral_last"].shape[0] // 3:].mean(0)
        sink = nl >= np.percentile(nl, 98)
        for k in CRITERIA:
            other = [o for o in CRITERIA if o != k][0]
            maps = {}
            for layers in explain.LAYERS:
                for query in explain.QUERIES:
                    for contrast in (False, True):
                        raw = {"last": z[f"{k}_last"], "text": z[f"{k}_text"], "grid": (t, gh, gw)}
                        neu = {"last": z["neutral_last"], "text": z["neutral_text"], "grid": (t, gh, gw)}
                        flat = explain.attention_map(raw, layers, query, neu if contrast else None).ravel()
                        for pp in ("none", "clip95", "sink"):
                            maps[f"attn|{layers}|{query}|{'contrast' if contrast else 'plain'}|{pp}"] = \
                                postproc(flat, pp, sink).reshape(gh, gw)
            yy, xx = np.mgrid[0:gh, 0:gw]
            maps["prior|uniform"] = np.ones((gh, gw))
            maps["prior|centre"] = np.exp(-(((yy - (gh - 1) / 2) / (gh / 4)) ** 2 + ((xx - (gw - 1) / 2) / (gw / 4)) ** 2))
            b = boxes[s][k]
            bm = np.zeros((100, 100))
            if b:
                x1, y1, x2, y2 = b
                bm[int(y1 * 100):max(int(y2 * 100), int(y1 * 100) + 1), int(x1 * 100):max(int(x2 * 100), int(x1 * 100) + 1)] = 1
            else:
                bm[:] = 1
            maps["box|qwen3vl-2b"] = bm
            for name, h in maps.items():
                lift, hit = score(h, masks[k])
                lift_o, _ = score(h, masks[other])
                rows.append({"image": s, "criterion": k, "setting": name, "lift": lift, "hit": hit,
                             "lift_other": lift_o, "gt_area": masks[k].mean()})
    df = pd.DataFrame(rows)
    df.to_csv(out / "pointing_rows.csv", index=False)
    df["selectivity"] = df.lift - df.lift_other
    summ = df.groupby("setting").agg(n=("image", "nunique"), lift_median=("lift", "median"),
                                     lift_mean=("lift", "mean"), hit=("hit", "mean"),
                                     selectivity_median=("selectivity", "median")).reset_index()
    per = df.groupby(["setting", "criterion"]).agg(lift_median=("lift", "median"), hit=("hit", "mean"),
                                                    sel=("selectivity", "median")).unstack("criterion")
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    summ = summ.merge(per.reset_index(), on="setting").sort_values("lift_median", ascending=False)
    summ.to_csv(out / "pointing_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gt", "maps", "eval"])
    p.add_argument("--images")
    p.add_argument("--img-dir")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    {"gt": cmd_gt, "maps": cmd_maps, "eval": cmd_eval}[a.cmd](a)
