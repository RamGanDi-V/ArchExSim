"""Order-based PoC metrics (no human labels).

Input: one row per similarity, columns
``method, editor, level, anchor_id, cond_aspect, other, score`` where ``other`` is
the compared image: ``"null"`` (null edit A0) or the aspect that was edited
(B_k). The reference image is always the anchor A. ``passed`` is the set of
``(anchor_id, editor, aspect)`` whose edit passed QC (include ``"null"`` rows).

Metrics (each comparison scores 1, 0.5 on a tie, 0):

1. ``aspect_sensitivity``: s(A, B_k | c_k) < s(A, B_j | c_k) for j != k
2. ``condition_swap``:     s(A, B_k | c_j) > s(A, B_k | c_k) for j != k
3. ``null_check``:         s(A, A0 | c_k)  > s(A, B_k | c_k)

A model that ignores the condition scores exactly 0.5 on condition_swap.
Confidence intervals: percentile bootstrap over anchors (the unit that was sampled).
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

TIE = 1e-6
METRICS = ("aspect_sensitivity", "condition_swap", "null_check")


def _cmp(lower: float, higher: float) -> float:
    """1 if lower < higher (beyond TIE), 0.5 on a tie, else 0."""
    d = higher - lower
    return 1.0 if d > TIE else (0.5 if abs(d) <= TIE else 0.0)


def comparisons(scores: pd.DataFrame, passed: set[tuple[str, str, str]] | None = None
                ) -> pd.DataFrame:
    """Expand scores into one row per comparison: metric, aspect, anchor, outcome."""
    rows = []
    keys = ["method", "editor", "level", "anchor_id"]
    for (method, editor, level, anchor), g in scores.groupby(keys, sort=False):
        s = {(r.cond_aspect, r.other): r.score for r in g.itertuples()}
        aspects = sorted({c for c, _ in s})
        ok = (lambda k: True) if passed is None else (lambda k: (anchor, editor, k) in passed)
        for k in aspects:
            if not ok(k) or (k, k) not in s:
                continue
            base = s[(k, k)]
            for j in aspects:
                if j == k or not ok(j):
                    continue
                if (k, j) in s:  # same condition, other edit should look more similar
                    rows.append((method, editor, level, anchor, k, "aspect_sensitivity",
                                 _cmp(base, s[(k, j)])))
                if (j, k) in s:  # same edit, other condition should look more similar
                    rows.append((method, editor, level, anchor, k, "condition_swap",
                                 _cmp(base, s[(j, k)])))
            if (k, "null") in s and ok("null"):
                rows.append((method, editor, level, anchor, k, "null_check",
                             _cmp(base, s[(k, "null")])))
    return pd.DataFrame(rows, columns=["method", "editor", "level", "anchor_id", "aspect",
                                       "metric", "outcome"])


def bootstrap_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float, float, int]:
    """Mean outcome and CI, resampling anchors with replacement."""
    if df.empty:
        return float("nan"), float("nan"), float("nan"), 0
    per = df.groupby("anchor_id")["outcome"].agg(["sum", "count"])
    sums, counts = per["sum"].to_numpy(), per["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    boots = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(sums.sum() / counts.sum()), float(lo), float(hi), int(counts.sum())


def summarize(comp: pd.DataFrame, by: Iterable[str] = ("method", "editor", "level", "metric"),
              n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    by = list(by)
    out = []
    for key, g in comp.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        mean, lo, hi, n = bootstrap_ci(g, n_boot, seed)
        out.append((*key, mean, lo, hi, n))
    return pd.DataFrame(out, columns=[*by, "mean", "ci_lo", "ci_hi", "n"])


def level_gap(comp: pd.DataFrame, hi: str = "L3", lo: str = "L1", n_boot: int = 2000,
              seed: int = 0) -> pd.DataFrame:
    """Difference in mean outcome between two condition levels, per method/editor/metric,
    with a paired bootstrap over anchors (H3: is L3 better than L1?)."""
    out = []
    for (m, e, met), g in comp.groupby(["method", "editor", "metric"]):
        a = g[g.level == hi].groupby("anchor_id")["outcome"].mean()
        b = g[g.level == lo].groupby("anchor_id")["outcome"].mean()
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        d = (a[common] - b[common]).to_numpy()
        rng = np.random.default_rng(seed)
        boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
        out.append((m, e, met, float(d.mean()), *np.quantile(boots, [0.025, 0.975]), len(d)))
    return pd.DataFrame(out, columns=["method", "editor", "metric", f"{hi}_minus_{lo}",
                                      "ci_lo", "ci_hi", "n_anchors"])
