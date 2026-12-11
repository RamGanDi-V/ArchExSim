import pandas as pd
import pytest

from archexsim.aspects import ASPECTS
from archexsim.poc.catpilot import CAT_ASPECTS, deltas, draft_one, edit_metrics, summarize_metrics


def _scores(oracle: bool) -> pd.DataFrame:
    """Two anchors, all 12 category edits + null. Oracle: only the edited aspect's condition drops,
    and the sibling condition drops half as much. Blind: every condition drops the same."""
    rows = []
    for an in ("x", "y"):
        for j in CAT_ASPECTS:
            rows.append(dict(method="m", editor="flux", level="L2", anchor_id=an, cond_aspect=j, cond=f"{an}|{j}",
                             other="null", score=0.95))
            for k in CAT_ASPECTS:
                if not oracle:
                    s = 0.80
                elif j == k:
                    s = 0.50
                elif j.split(":")[0] == k.split(":")[0]:
                    s = 0.70
                else:
                    s = 0.94
                rows.append(dict(method="m", editor="flux", level="L2", anchor_id=an, cond_aspect=j,
                                 cond=f"{an}|{j}", other=k, score=s))
    return pd.DataFrame(rows)


def test_aspects_registered():
    assert all(k in ASPECTS for k in CAT_ASPECTS) and len(CAT_ASPECTS) == 12


def test_metrics_oracle_vs_blind():
    em = edit_metrics(deltas(_scores(True)))
    assert len(em) == 24
    s = summarize_metrics(em, n_boot=50).iloc[0]
    assert s.hit_across == 1.0 and s.hit_within == 1.0 and s.mean_target_rank == 1.0
    assert s.null_check == 1.0 and s.median_off_target_ratio < 0.1
    b = summarize_metrics(edit_metrics(deltas(_scores(False))), n_boot=50).iloc[0]
    assert b.hit_across == 0.5 and b.hit_within == 0.5  # ties count half


def test_draft_parses_answer(monkeypatch):
    from PIL import Image

    import archexsim.poc.catpilot as cp

    ans = {"facade_viewpoint": "frontal", "specs": [
        {"category": "openings", "slot": "a", "target": "windows", "attribute": "arrangement",
         "instruction": "Move the windows.", "conditions": {l: f"{l} text" for l in ("L0", "L1", "L2", "L3")},
         "feasible": True},
        {"category": "nonsense", "slot": "a", "instruction": "x"}]}
    import json
    monkeypatch.setattr(cp, "_chat", lambda *a, **k: json.dumps(ans))
    specs = draft_one(Image.new("RGB", (64, 48)), "syn00", "m")
    assert [s.aspect for s in specs] == ["openings:a"]
    assert specs[0].target == "windows / arrangement" and specs[0].reviewed_by == "auto-pilot"
    assert "Keep everything else identical" in specs[0].full_instruction()


def test_teacher_ask_is_condition_specific(tmp_path):
    import numpy as np
    from PIL import Image

    from archexsim.condenc.teacher import TeacherAsk

    vocab = {}

    def embed(texts):
        out = []
        for t in texts:
            v = np.zeros(16); v[vocab.setdefault(t, len(vocab)) % 16] = 1.0; out.append(v)
        return np.array(out)

    # describes the window only in image "b" differently; the roof is the same everywhere
    def describe(jpeg, cond):
        return "arched windows" if "window" in cond and jpeg == SIZES["b"] else f"same {cond}"

    imgs = {"a": Image.new("RGB", (64, 48), "white"), "b": Image.new("RGB", (64, 48), (200, 30, 30))}
    from archexsim.condenc.teacher import _jpeg
    SIZES = {k: _jpeg(v, 512) for k, v in imgs.items()}
    m = TeacherAsk(model="m", cache=str(tmp_path), describe=describe, embed=embed)
    m.set_inputs(imgs, {"w": "the windows", "r": "the roof"})
    m.prepare({(i, c) for i in imgs for c in ("w", "r")})
    assert m.sim("a", "b", "r") == 1.0 and m.sim("a", "b", "w") < 0.5


def test_nuisances_and_invariance_metric():
    from PIL import Image

    from archexsim.poc.catpilot import NUISANCES, invariance_metrics, nuisance

    im = Image.new("RGB", (80, 60), (120, 90, 60))
    for k in NUISANCES:
        assert nuisance(im, k).size == im.size
    rows = []
    for k in ("openings:a", "openings:b"):
        rows.append(dict(method="m", level="L2", editor="flux", anchor_id="x", cond_aspect=k, other=k, score=0.6))
        for n in ("nuis:blur", "nuis:jpeg"):
            rows.append(dict(method="m", level="L2", editor="nuisance", anchor_id="x", cond_aspect=k, other=n, score=0.95))
    r = invariance_metrics(pd.DataFrame(rows)).iloc[0]
    assert r.auc == 1.0 and r.nuisance_ratio < 0.2
