import json

import numpy as np
import pytest

from archexsim.adapt.data import GENERIC_PROMPT, make_examples
from archexsim.adapt.featset import auc, query_rows, summarize
from archexsim.adapt.jobs import plan
from archexsim.condenc.data import CATEGORIES, sentences_of


def _rec(name, project):
    cats = {c: {lv: f"{c} {lv} {name}" for lv in ("L1", "L2", "L3")}
            for c in CATEGORIES if c != "composition"}
    return {"image_path": name, "project": project, "status": "ok", "model": "t",
            "description": {"categories": cats, "composition": {"L1": "a", "L2": "b", "L3": "c"}}}


def _sents(n=20):
    out = []
    for i in range(n):
        out += sentences_of(_rec(f"im{i}.jpg", f"P{i}"))
    return out


def test_arms_share_targets_and_differ_only_in_prompt():
    s = _sents()
    ims = sorted({x.image for x in s})
    a = make_examples(s, ims, "crit", 10, 2, seed=3)
    b = make_examples(s, ims, "generic", 10, 2, seed=3)
    assert len(a) == len(b) == 20
    assert [(e.image, e.category, e.level, e.target) for e in a] == \
           [(e.image, e.category, e.level, e.target) for e in b]
    assert all(e.prompt == GENERIC_PROMPT for e in b)
    assert all(e.prompt != GENERIC_PROMPT and "of this building" in e.prompt for e in a)
    assert all(e.level in ("L1", "L2") and e.category != "composition" for e in a)
    assert all(e.category.split("_")[0] in e.target for e in a)  # target is the category's sentence


def test_featset_metrics():
    assert auc([2, 3], [1]) == 1.0 and auc([1], [1]) == 0.5
    sset = {"queries": [0, 1, 2], "cand": {"0": [10, 11, 12], "1": [10, 11], "2": [11, 13]},
            "labels": {"10": "1", "11": "0", "12": "1", "13": "?"}}
    score = {10: 0.9, 11: 0.1, 12: 0.5}
    rows = query_rows(sset, lambda q, c: score[c])
    assert [r["q"] for r in rows] == [0, 1]  # query 2 has one usable candidate class only
    assert all(r["auc"] == 1.0 for r in rows)
    flipped = query_rows(sset, lambda q, c: -score[c])
    s = summarize(flipped, rows)
    assert s["auc"] == 0.0 and s["diff_vs_ref"] == -1.0 and s["n_queries"] == 2


def test_jobs_plan():
    j = plan(catpilot_data="/d/cat")
    ids = [x["id"] for x in j]
    assert ids == sorted(ids) and len(j) == 5
    assert "--arm crit" in j[1]["cmd"] and "--arm generic" in j[2]["cmd"]
    assert "crit=" in j[3]["env"]["ARCHEXSIM_ADAPTERS"]
    assert all("key" not in json.dumps(x).lower() for x in j)  # no secrets in job files


def test_lora_gain_and_roundtrip():
    torch = pytest.importorskip("torch")
    from torch import nn

    from archexsim.adapt.lora import add_lora, adapter_state, load_adapter_state, parse_blocks, set_gain

    assert parse_blocks("last:2", 5) == [3, 4] and parse_blocks("0,2", 5) == [0, 2]

    class Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(4, 12)
            self.attn.proj = nn.Linear(4, 4)

        def forward(self, x):
            return self.attn.proj(self.attn.qkv(x)[..., :4])

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Module()
            self.visual.blocks = nn.ModuleList([Blk(), Blk()])
            self.lm = nn.Linear(4, 4)

        def forward(self, x):
            for b in self.visual.blocks:
                x = b(x)
            return self.lm(x)

    torch.manual_seed(0)
    m = M()
    x = torch.randn(3, 4)
    ref = m(x).detach()
    names = add_lora(m, r=2, alpha=4)
    assert len(names) == 4 and not m.lm.weight.requires_grad
    for mod in m.modules():
        if hasattr(mod, "B"):
            nn.init.normal_(mod.B)
    set_gain(m, 0.0)
    assert torch.equal(m(x), ref)
    set_gain(m, 1.0)
    y1 = m(x).detach()
    assert not torch.allclose(y1, ref)
    st = adapter_state(m)
    torch.manual_seed(0)
    m2 = M()
    add_lora(m2, r=2, alpha=4)
    load_adapter_state(m2, st)
    assert torch.allclose(m2(x), y1)
