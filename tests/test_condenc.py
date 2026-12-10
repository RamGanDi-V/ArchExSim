import json
import random

import pytest

from archexsim.condenc.data import CATEGORIES, CONDITION_TEXTS, NO_CONDITION, index_by_image, \
    load_runs, sample_batch, sentences_of, split_images


def _rec(name, project, model="t1", empty_openings=False):
    cats = {c: {"L1": f"{c} l1 {name}", "L2": f"{c} l2 {name}", "L3": f"{c} l3 {name}"}
            for c in CATEGORIES if c != "composition"}
    if empty_openings:
        cats["openings"] = {"L1": "", "L2": "", "L3": ""}
    return {"image_path": f"sub/{name}", "project": project, "status": "ok", "model": model,
            "description": {"categories": cats,
                            "composition": {"L1": "c1", "L2": "c2", "L3": f"comp {name}"}}}


def test_sentences_of_skips_empty_and_failed():
    s = sentences_of(_rec("a.jpg", "P", empty_openings=True))
    assert len(s) == 6 * 3
    assert all(x.image == "a.jpg" and x.teacher == "t1" for x in s)
    assert not any(x.category == "openings" for x in s)
    assert sentences_of({**_rec("b.jpg", "P"), "status": "error"}) == []


def test_load_runs_two_teachers(tmp_path):
    for t in ("t1", "t2"):
        with open(tmp_path / f"{t}.jsonl", "w") as f:
            for i in range(3):
                f.write(json.dumps(_rec(f"{i}.jpg", f"P{i}", t)) + "\n")
    sents, project = load_runs([tmp_path / "t1.jsonl", tmp_path / "t2.jsonl"])
    assert len(sents) == 2 * 3 * 7 * 3
    assert project == {"0.jpg": "P0", "1.jpg": "P1", "2.jpg": "P2"}
    idx = index_by_image(sents)
    assert sorted(idx["0.jpg"]) == ["t1", "t2"]


def test_split_keeps_projects_and_near_dups_together():
    images = [f"{p}_{i}.jpg" for p in range(40) for i in range(3)]
    project = {im: im.split("_")[0] for im in images}
    dups = [("0_0.jpg", "39_2.jpg")]
    tr, va = split_images(images, project, 0.2, dups, seed=1)
    assert tr | va == set(images) and not tr & va
    assert 0.1 < len(va) / len(images) < 0.35
    for p in range(40):
        group = {f"{p}_{i}.jpg" for i in range(3)}
        assert group <= tr or group <= va
    assert ("0_0.jpg" in va) == ("39_2.jpg" in va)
    assert split_images(images, project, 0.2, dups, seed=1) == (tr, va)


def test_sample_batch_has_cross_aspect_queries():
    sents = [s for i in range(10) for s in sentences_of(_rec(f"{i}.jpg", f"P{i}"))]
    idx = index_by_image(sents)
    rng = random.Random(0)
    b = sample_batch(sorted(idx), idx, rng, n_images=4, cats_per_image=3, cond_dropout=0.0,
                     levels=("L3",), sents=sents)
    assert len(b) == 12
    for im, cond, t in b:
        s = sents[t]
        assert s.image == im and s.level == "L3"
        assert cond in CONDITION_TEXTS[s.category]
    per_img = {}
    for im, _, t in b:
        per_img.setdefault(im, set()).add(sents[t].category)
    assert all(len(c) == 3 for c in per_img.values())  # same image, different categories


def test_condition_dropout_only_on_composition():
    sents = [s for i in range(30) for s in sentences_of(_rec(f"{i}.jpg", f"P{i}"))]
    idx = index_by_image(sents)
    b = sample_batch(sorted(idx), idx, random.Random(0), 30, 7, cond_dropout=1.0, sents=sents)
    for _, cond, t in b:
        assert (cond == NO_CONDITION) == (sents[t].category == "composition")


def test_info_nce_prefers_matching_targets():
    torch = pytest.importorskip("torch")
    from archexsim.condenc.model import info_nce

    t = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    good = info_nce(t, t, torch.tensor(3.0))
    bad = info_nce(t.flip(0), t, torch.tensor(3.0))
    assert good < bad
