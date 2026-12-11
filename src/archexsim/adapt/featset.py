"""Before/after metric on real photos: among LOOK-ALIKE candidates, does the criterion-conditioned
similarity rank feature-sharing buildings above the others?

Set files (``set_<F>.json``, from figures/feature_check, CC0/PD photos of PD12M)::

    {"feature": "F1", "criterion": "...", "aspect": "...", "locate": "...",
     "queries": [idx, ...], "cand": {"<q>": [idx, ...]}, "labels": {"<idx>": "1" | "0"}}

``manifest.csv`` maps idx -> url (idx,pd12m_id,url,license,...). Candidates were picked by
DINOv2 / CLIP nearest neighbours of each query, so they all look alike; labels say whether a
candidate shares the feature (one labeller so far, Claude; human check pending).

Per query: AUC of s(query, cand | condition) for sharing vs not sharing (0.5 = chance); queries
with only one class are skipped. Reported: mean over queries with a query-bootstrap 95% CI, the
paired difference to ``--ref`` (bootstrap over the same queries), score spread (mean within-pool
std, pos-neg gap), and, for adapted DIOR, the cosine drift of embeddings from the base model.

    python -m archexsim.adapt.featset --sets evalsets/lookalike_v1 --cache /content/featset_imgs \
        --methods dior-adapt:base:0,dior-adapt:crit:1,dinov2 --ref dior-adapt:base:0 --out OUT
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path

import numpy as np

COND_FIELDS = ("criterion", "aspect")


# ------------------------------------------------------------------ pure metrics
def auc(pos, neg) -> float:
    p = np.asarray(pos, dtype=float)[:, None]
    n = np.asarray(neg, dtype=float)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def query_rows(sset: dict, sim) -> list[dict]:
    """sim(q, c) -> float. One row per usable query."""
    rows = []
    lab = sset["labels"]
    for q in sset["queries"]:
        cands = [c for c in sset["cand"].get(str(q), []) if lab.get(str(c)) in ("0", "1")]
        y = np.array([lab[str(c)] == "1" for c in cands])
        if len(cands) == 0 or y.all() or not y.any():
            continue
        s = np.array([sim(q, c) for c in cands])
        rows.append({"q": q, "n": len(cands), "pos": int(y.sum()), "auc": auc(s[y], s[~y]),
                     "std": float(s.std()), "gap": float(s[y].mean() - s[~y].mean())})
    return rows


def boot_ci(x, n_boot: int = 5000, seed: int = 0) -> list[float]:
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(rows: list[dict], ref_rows: list[dict] | None = None) -> dict:
    a = np.array([r["auc"] for r in rows])
    out = {"n_queries": len(rows), "auc": float(a.mean()) if len(a) else float("nan"),
           "auc_ci95": boot_ci(a), "spread_std": float(np.mean([r["std"] for r in rows])) if rows else None,
           "pos_neg_gap": float(np.mean([r["gap"] for r in rows])) if rows else None}
    if ref_rows is not None:
        ref = {r["q"]: r["auc"] for r in ref_rows}
        d = np.array([r["auc"] - ref[r["q"]] for r in rows if r["q"] in ref])
        out["diff_vs_ref"] = float(d.mean()) if len(d) else None
        out["diff_ci95"] = boot_ci(d)
    return out


# ------------------------------------------------------------------ data
def load_sets(folder: Path) -> tuple[list[dict], dict[int, str]]:
    sets = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("set_*.json"))]
    urls = {}
    with open(folder / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            urls[int(r["idx"])] = r["url"]
    return sets, urls


def needed_ids(sets: list[dict]) -> list[int]:
    ids = set()
    for s in sets:
        ids |= set(s["queries"])
        for q, cs in s["cand"].items():
            ids |= set(cs)
    return sorted(ids)


def fetch_images(ids, urls: dict[int, str], cache: Path, long_side: int = 1024):
    import requests
    from PIL import Image

    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for i in ids:
        p = cache / f"{i}.jpg"
        if not p.exists():
            r = requests.get(urls[i], timeout=60)
            r.raise_for_status()
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            s = long_side / max(im.size)
            if s < 1:
                im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
            im.save(p, quality=92)
        out[i] = Image.open(p).convert("RGB")
    return out


# ------------------------------------------------------------------ main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("/content/featset_imgs"))
    ap.add_argument("--methods", required=True)
    ap.add_argument("--ref", default="", help="method for paired differences")
    ap.add_argument("--conds", default=",".join(COND_FIELDS), help="which set fields are conditions")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-queries", type=int, default=0, help="smoke tests: first N queries per set")
    a = ap.parse_args(argv)

    from ..poc.embedders import build_methods

    sets, urls = load_sets(a.sets)
    if a.max_queries:
        sets = [{**s, "queries": s["queries"][:a.max_queries]} for s in sets]
        for s in sets:
            s["cand"] = {str(q): s["cand"][str(q)] for q in s["queries"]}
    imgs = fetch_images(needed_ids(sets), urls, a.cache)
    fields = [f for f in a.conds.split(",") if f]
    conds = {f"{s['feature']}:{f}": s[f] for s in sets for f in fields if s.get(f)}
    names = [m for m in a.methods.split(",") if m]
    if a.ref and a.ref in names:  # ref first, so its rows exist for the paired differences
        names = [a.ref] + [m for m in names if m != a.ref]
    a.out.mkdir(parents=True, exist_ok=True)
    rows_all, summary, embs = [], {}, {}
    for m in build_methods(names):
        m.set_inputs(imgs, conds)
        need = {(i, c) for s in sets for c in conds if c.startswith(s["feature"] + ":")
                for i in [*s["queries"], *(x for v in s["cand"].values() for x in v)]}
        if not getattr(m, "uses_condition", False):
            need = {(i, next(iter(conds))) for i, _ in need}
        m.prepare(need)
        for s in sets:
            for c in conds:
                if not c.startswith(s["feature"] + ":"):
                    continue
                cc = c if getattr(m, "uses_condition", False) else next(iter(conds))
                rows = query_rows(s, lambda q, x: m.sim(q, x, cc))
                key = f"{m.name}|{c}"
                ref_rows = summary.get(f"{a.ref}|{c}", {}).get("_rows") if a.ref else None
                summary[key] = {**summarize(rows, ref_rows), "_rows": rows}
                rows_all += [{"method": m.name, "cond": c, **r} for r in rows]
                print(f"[featset] {key}: AUC {summary[key]['auc']:.3f} {summary[key]['auc_ci95']}"
                      + (f" diff {summary[key].get('diff_vs_ref')}" if ref_rows else ""), flush=True)
        if hasattr(m, "emb") and m.name.startswith("dior-adapt:"):
            embs[m.name] = dict(m.emb)
        m.unload()
    if a.ref in embs:  # embedding drift from the base model (1 = unchanged)
        base = embs[a.ref]
        for n, e in embs.items():
            cos = [float(e[k] @ base[k]) for k in e if k in base]
            for key in summary:
                if key.startswith(n + "|"):
                    summary[key]["cos_to_ref"] = float(np.mean(cos)) if cos else None
    clean = {k: {kk: vv for kk, vv in v.items() if kk != "_rows"} for k, v in summary.items()}
    (a.out / "featset_summary.json").write_text(json.dumps(clean, indent=2))
    with open(a.out / "featset_per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "cond", "q", "n", "pos", "auc", "std", "gap"])
        w.writeheader()
        w.writerows(rows_all)
    res = os.environ.get("ARCHEXSIM_RESULT_DIR")
    if res and Path(res).resolve() != a.out.resolve():
        Path(res).mkdir(parents=True, exist_ok=True)
        for fn in ("featset_summary.json", "featset_per_query.csv"):
            (Path(res) / fn).write_bytes((a.out / fn).read_bytes())
    return clean


if __name__ == "__main__":
    main()
