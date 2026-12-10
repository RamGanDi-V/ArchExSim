import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from archexsim.anchors import Anchor, AnchorStore
from archexsim.poc import LEVELS, POC_ASPECTS
from archexsim.poc.build import ItemStore, cmd_edit, cmd_qc, poc_paths, qc_verdict, stable_seed
from archexsim.poc.commons import normalize_license
from archexsim.poc.embedders import ALL_METHODS, Method, build_methods
from archexsim.poc.evaluate import comparisons, level_gap, summarize
from archexsim.poc.run import case_probe, collect, plan, report, score_all
from archexsim.poc.spec import EditSpec, SpecStore, parse_specs


def _answer():
    specs = []
    for k in POC_ASPECTS:
        specs.append({"aspect": k, "target": "windows", "instruction": f"change {k}",
                      "conditions": {"L0": "the windows",
                                     "L1": "windows in rows",
                                     "L2": "tall windows in evenly spaced rows",
                                     "L3": "five tall windows in each of four evenly spaced rows"},
                      "feasible": True})
    return "Here: " + json.dumps({"facade_viewpoint": "frontal", "specs": specs})


def test_parse_specs_and_review(tmp_path):
    specs = parse_specs(_answer(), "a1", "test-model")
    assert [s.aspect for s in specs] == list(POC_ASPECTS)
    assert all(not s.problems() for s in specs)
    assert specs[0].full_instruction().startswith("change position")
    assert "Keep everything else identical" in specs[0].full_instruction()
    store = SpecStore(tmp_path / "specs.jsonl")
    store.append(specs)
    s = store.review("a1__count", "yk", conditions={"L3": "six windows per floor on four floors"})
    assert s.edited_fields == ["conditions.L3"] and s.reviewed_by == "yk"
    assert store.all()["a1__count"].conditions["L3"].startswith("six")


def test_spec_problems_flags_judging_words():
    s = EditSpec("a", "shape", "t", "do", {"L0": "x", "L1": "a protected arrangement",
                                          "L2": "y y", "L3": "z"})
    p = s.problems()
    assert any("judging word" in x for x in p) and any("L3 is not longer" in x for x in p)


def test_parse_specs_missing_aspect():
    with pytest.raises(ValueError):
        parse_specs('{"specs": []}', "a", "m")


@pytest.mark.parametrize("raw,ok", [("CC BY 4.0", "CC BY 4.0"), ("CC BY-SA 4.0", None),
                                    ("CC0", "CC0"), ("Public domain", "PD"),
                                    ("CC BY-NC 2.0", None), ("", None), ("CC-BY-2.0", "CC BY 2.0")])
def test_normalize_license(raw, ok):
    assert normalize_license(raw) == ok


def _scores(oracle: bool, anchors=("a1", "a2", "a3")):
    """Synthetic scores. Oracle: low only when condition aspect == edited aspect."""
    rows = []
    rng = np.random.default_rng(0)
    for an in anchors:
        mag = {k: rng.uniform(0.3, 0.9) for k in POC_ASPECTS}  # edit magnitude
        for lv in LEVELS:
            for k in POC_ASPECTS:
                for other in [*POC_ASPECTS, "null"]:
                    if oracle:
                        s = 0.2 if other == k else 0.9
                    else:
                        s = 1.0 if other == "null" else 1 - mag[other]
                    rows.append(dict(method="m", editor="e", level=lv, anchor_id=an,
                                     cond_aspect=k, other=other, score=s))
    return pd.DataFrame(rows)


def test_metrics_oracle_and_condition_blind():
    comp = comparisons(_scores(True))
    summ = summarize(comp, n_boot=200)
    assert (summ["mean"] == 1.0).all()
    blind = summarize(comparisons(_scores(False)), n_boot=200)
    cs = blind[blind.metric == "condition_swap"]["mean"]
    assert np.allclose(cs, 0.5)
    ns = blind[blind.metric == "null_check"]["mean"]
    assert np.allclose(ns, 1.0)
    gap = level_gap(comparisons(_scores(True)), n_boot=100)
    assert np.allclose(gap["L3_minus_L1"], 0.0)


def test_metrics_respect_qc():
    sc = _scores(True, anchors=("a1",))
    passed = {("a1", "e", k) for k in ("position", "size")}
    comp = comparisons(sc, passed)
    assert set(comp.aspect) == {"position", "size"}
    assert "null_check" not in set(comp.metric)


class PixelMethod(Method):
    """Fake conditional method: compares mean color, scaled by condition length."""

    name = "pixel"
    uses_condition = True

    def prepare(self, needed):
        self.mean = {i: np.asarray(self.images[i], dtype=float).mean() for i, _ in needed}

    def sim(self, a, b, cond):
        return -abs(self.mean[a] - self.mean[b]) * (1 + len(self.conds.get(cond, "")) / 100)


def _setup_data(tmp_path, n_anchor=2):
    astore = AnchorStore(tmp_path)
    for i in range(n_anchor):
        astore.add(Image.new("RGB", (32, 24), (40 * i, 80, 120)),
                   Anchor(id=f"a{i}", path="", license="CC BY 4.0", source_url="u"))
    specs_path, _ = poc_paths(tmp_path)
    store = SpecStore(specs_path)
    for i in range(n_anchor):
        specs = parse_specs(_answer(), f"a{i}", "test-model")
        for s in specs:
            s.reviewed_by = "test"
        store.append(specs)


def test_build_and_run_end_to_end(tmp_path):
    _setup_data(tmp_path)
    cmd_edit(tmp_path, ["identity"])
    cmd_edit(tmp_path, ["identity"])  # second run skips finished items
    _, items_path = poc_paths(tmp_path)
    items = ItemStore(items_path).all()
    assert len(items) == 2 * (len(POC_ASPECTS) + 1)
    assert len(items_path.read_text().splitlines()) == len(items)
    assert items[0].seed == stable_seed(items[0].anchor_id, items[0].aspect, "identity")

    specs, items, images, qc, passed = collect(tmp_path, include_unchecked=True)
    assert set(qc.verdict) == {"unchecked"} and len(passed) == len(items)
    conds, todo = plan(specs, items, list(LEVELS))
    assert len(conds) == 2 * 5 * 4 and len(todo) == 2 * 4 * 5 * 6
    scores = score_all([PixelMethod()], images, conds, todo)
    comp = comparisons(scores, passed)
    summ = summarize(comp, n_boot=50)
    assert set(summ.metric) == {"aspect_sensitivity", "condition_swap", "null_check"}
    text = report(tmp_path, qc, summ, level_gap(comp, n_boot=50),
                  summarize(comp, by=("method", "level", "metric", "aspect"), n_boot=50), None)
    assert "condition_swap" in text and "| method |" in text


def test_unreviewed_specs_are_skipped(tmp_path):
    astore = AnchorStore(tmp_path)
    astore.add(Image.new("RGB", (16, 16)), Anchor(id="a0", path="", license="CC0"))
    SpecStore(poc_paths(tmp_path)[0]).append(parse_specs(_answer(), "a0", "m"))
    cmd_edit(tmp_path, ["identity"])
    items = ItemStore(poc_paths(tmp_path)[1]).all()
    assert [i.aspect for i in items] == ["null"]


def test_qc_verdict_rules():
    ok = {"requested_change_done": True, "other_changes_severity": 1, "image_quality_ok": True}
    assert qc_verdict({"judges": {"m1": ok, "m2": ok}}, "count") == "pass"
    bad = dict(ok, other_changes_severity=3)
    assert qc_verdict({"judges": {"m1": ok, "m2": bad}}, "count") == "fail"
    # null: minor regeneration drift passes even if a judge says "not unchanged"; big change fails
    drift = dict(ok, requested_change_done=False, other_changes_severity=1)
    assert qc_verdict({"judges": {"m1": ok, "m2": drift}}, "null") == "pass"
    assert qc_verdict({"judges": {"m1": ok, "m2": bad}}, "null") == "fail"
    assert qc_verdict({"judges": "ARCHEXSIM_QC_JUDGES not set"}, "count") == "unchecked"
    assert qc_verdict({"judges": {"m1": {"error": "x"}}}, "count") == "unchecked"


def test_qc_without_judges_or_lpips(tmp_path, monkeypatch):
    monkeypatch.delenv("ARCHEXSIM_QC_JUDGES", raising=False)
    _setup_data(tmp_path, n_anchor=1)
    cmd_edit(tmp_path, ["identity"])
    cmd_qc(tmp_path)  # LPIPS may be missing here; must not crash
    _, _, _, qc, _ = collect(tmp_path, include_unchecked=False)
    assert len(qc) == len(POC_ASPECTS) + 1


def test_case_probe_with_fake_images(tmp_path):
    (tmp_path / "c").mkdir()
    for n in ("x1", "x2", "y"):
        Image.new("RGB", (20, 10), (len(n) * 50, 0, 0)).save(tmp_path / "c" / f"{n}.png")
    cfg = {"images": {"A": {"files": ["x1.png", "x2.png"]}, "B": {"files": ["y.png"]}},
           "probes": [{"case": "c", "a": "A", "b": "B", "id": "P1", "condition": "short",
                       "court": "similar"},
                      {"case": "c", "a": "A", "b": "B", "id": "P2",
                       "condition": "a much longer condition sentence", "court": "different"}]}
    f = tmp_path / "probe.json"
    f.write_text(json.dumps(cfg))
    df = case_probe([PixelMethod()], tmp_path / "c", f)
    assert list(df.rank_in_pair) == [1.0, 2.0]


def test_repo_case_probe_file_is_valid():
    cfg = json.loads(open("poc/case_probe.json", encoding="utf-8").read())
    for p in cfg["probes"]:
        assert p["a"] in cfg["images"] and p["b"] in cfg["images"]
        assert p["court"] in {"similar", "different", "different_minor", "common_idea_level",
                              "not_compared", "unknown"}
        assert p["protection"] in {"protected", "not_decided", "filtered"}
        img = cfg["images"][p["a"]]
        assert ("url" in img) != ("files" in img)


def test_build_methods_names():
    ms = build_methods(ALL_METHODS)  # constructs only; no weights are loaded
    assert [m.name for m in ms] == ALL_METHODS
    assert [m.uses_condition for m in ms] == [False, True, False, True, False, True, True, False]
    with pytest.raises(KeyError):
        build_methods(["nope"])


def test_share_bundle_and_logs(tmp_path):
    import sys
    import zipfile

    from archexsim.poc.share import bundle, redact, run_logged, status_md

    data = tmp_path / "data"
    _setup_data(data, n_anchor=1)
    cmd_edit(data, ["identity"])
    fake_key = "sk-or-" + "x" * 30
    code = run_logged([sys.executable, "-c", f"print('key={fake_key}'); print('step ok')"],
                      tmp_path / "logs" / "1_test.log")
    assert code == 0
    log = (tmp_path / "logs" / "1_test.log").read_text()
    assert "step ok" in log and fake_key not in log and "[REDACTED]" in log
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "report.md").write_text("# report")
    (run / "summary.csv").write_text("a,b\n1,2\n")
    (run / "big.png").write_bytes(b"not text")
    st = status_md(tmp_path, data)
    assert "1/0/0" not in st and "0/0/1" in st and "r1" in st
    z = bundle(tmp_path, data)
    names = zipfile.ZipFile(z).namelist()
    assert "STATUS.md" in names and "run_r1/report.md" in names and "logs/1_test.log" in names
    assert "sheets/a0.jpg" in names and "data/specs.jsonl" in names
    assert not any(n.endswith(".png") for n in names)
    assert redact("Bearer abcdefghijklmnopqrstuvwxyz123") == "[REDACTED]"


def test_features_handles_tensor_and_model_output():
    from types import SimpleNamespace

    from archexsim.poc.embedders import _features

    class T:  # minimal tensor stand-in
        def __init__(self, a):
            self.a = np.asarray(a, dtype=float)
            self.shape = self.a.shape

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    model = SimpleNamespace(config=SimpleNamespace(projection_dim=2),
                            visual_projection=lambda t: T(t.a[:, :2] * 10))
    assert _features(T([[1.0, 2.0]]), model, "visual_projection").tolist() == [[1.0, 2.0]]
    out = SimpleNamespace(pooler_output=T([[1.0, 2.0, 3.0]]))  # v5 output, not yet projected
    assert _features(out, model, "visual_projection").tolist() == [[10.0, 20.0]]
    out = SimpleNamespace(pooler_output=T([[4.0, 5.0]]))  # v5 output, already projected
    assert _features(out, model, "visual_projection").tolist() == [[4.0, 5.0]]
    siglip = SimpleNamespace(config=SimpleNamespace())
    assert _features(out, siglip, "visual_projection").tolist() == [[4.0, 5.0]]


def test_report_with_case_probe_only(tmp_path):
    empty = pd.DataFrame(columns=["method", "editor", "level", "metric", "aspect", "mean",
                                  "ci_lo", "ci_hi", "n"])
    case = pd.DataFrame([dict(method="clip", id="C28", condition="c", court="similar",
                              score=0.8, rank_in_pair=1.0)])
    qc = pd.DataFrame(columns=["editor", "aspect", "verdict", "changed_aspects"])
    text = report(tmp_path, qc, empty, pd.DataFrame(), empty, case)
    assert "Case-law probe" in text and (tmp_path / "report.md").exists()


def test_case_images_download_and_crop(tmp_path, monkeypatch):
    import io as _io

    from archexsim.poc import case_images

    buf = _io.BytesIO()
    im = Image.new("RGB", (40, 20), (255, 0, 0))
    im.paste((0, 0, 255), (20, 0, 40, 20))
    im.save(buf, format="PNG")

    class R:
        content = buf.getvalue()

        def raise_for_status(self):
            pass

    calls = []
    monkeypatch.setattr(case_images.requests, "get", lambda url, **k: calls.append(url) or R())
    probe = {"images": {"L": {"url": "http://x/p.png", "crop": "left"},
                        "R": {"url": "http://x/p.png", "crop": "right"},
                        "F": {"files": ["a.png"]}},
             "probes": [{"case": "c", "a": "L", "b": "R", "id": "1", "condition": "c",
                         "court": "similar"}]}
    f = tmp_path / "p.json"
    f.write_text(json.dumps(probe))
    done = case_images.download(f, tmp_path)
    assert done == ["L", "R"] and len(calls) == 1  # same url fetched once
    left = Image.open(case_images.public_path(tmp_path, "L"))
    right = Image.open(case_images.public_path(tmp_path, "R"))
    assert left.size == (20, 20) and left.getpixel((5, 5))[0] > 200
    assert right.getpixel((5, 5))[2] > 200
    assert case_images.download(f, tmp_path) == []  # already there
    df = case_probe([PixelMethod()], tmp_path, f)
    assert len(df) == 1


def test_repo_case_whatif_file_is_valid():
    from archexsim.poc.case_whatif import load_config

    cfg = load_config("poc/case_whatif.json")
    probes = json.loads(open(cfg["probe_file"], encoding="utf-8").read())
    by_id = {p["id"]: p for p in probes["probes"]}
    ids = [e["id"] for e in cfg["edits"]]
    assert len(ids) == len(set(ids))
    for e in cfg["edits"]:
        assert e["base"] in probes["images"]
        assert e["court"]
        if e["kind"] in ("removal", "transplant"):
            assert e["target_probes"]
            for t in e["target_probes"]:
                assert by_id[t]["b"] == e["base"], (e["id"], t)
                assert by_id[t].get("enabled", True)
        else:
            assert not e["target_probes"]


def test_case_whatif_edit_score_and_summary(tmp_path):
    from archexsim.poc.case_whatif import WhatIfStore, cmd_draft, cmd_edit, score, summarize

    (tmp_path / "c").mkdir()
    Image.new("RGB", (20, 10), (200, 0, 0)).save(tmp_path / "c" / "a.png")
    Image.new("RGB", (20, 10), (180, 0, 0)).save(tmp_path / "c" / "b.png")
    probe_cfg = {"images": {"A": {"files": ["a.png"]}, "B": {"files": ["b.png"]}},
                 "probes": [{"case": "c", "a": "A", "b": "B", "id": "P1", "condition": "x",
                             "court": "similar"},
                            {"case": "c", "a": "A", "b": "B", "id": "P2", "condition": "yy",
                             "court": "different"}]}
    cfg = {"edits": [{"id": "R", "case": "c", "base": "B", "kind": "removal", "aspect": "shape",
                      "target_probes": ["P1"], "expect": "down", "instruction": "remove it",
                      "court": "q"},
                     {"id": "N", "case": "c", "base": "B", "kind": "null", "aspect": "null",
                      "target_probes": [], "expect": "flat", "instruction": "same", "court": "-"}]}
    cmd_edit(tmp_path / "c", cfg, probe_cfg, ["identity"])  # no spec-model draft yet: only null
    store = WhatIfStore(tmp_path / "c")
    assert {i.edit_id for i in store.all()} == {"N"}
    cmd_draft(tmp_path / "c", cfg, probe_cfg, "fake-model",
              asker=lambda m, img, e: {"instruction": "remove the thing on the left",
                                       "target_visible": True, "feasible": True, "why_not": ""})
    cmd_edit(tmp_path / "c", cfg, probe_cfg, ["identity"])
    assert {i.edit_id for i in store.all()} == {"R", "N"}
    r = next(i for i in store.all() if i.edit_id == "R")
    assert r.instruction.startswith("remove the thing on the left")
    cmd_edit(tmp_path / "c", cfg, probe_cfg, ["identity"])  # finished items are skipped
    assert len(store.path.read_text().splitlines()) == 2
    df = score([PixelMethod()], tmp_path / "c", cfg, probe_cfg)
    assert len(df) == 4 and np.allclose(df.delta, 0)  # identity edit: nothing moves
    assert set(df[df.edit_id == "R"].baseline) == {"null_edit"}
    assert set(df[df.edit_id == "N"].baseline) == {"original"}
    s = summarize(df).set_index("edit_id")
    assert s.loc["R", "selectivity"] == 0 and not s.loc["R", "hit"]
    # a method whose target score drops while the other stays: selectivity > 0, rank 1
    df.loc[(df.edit_id == "R") & df.is_target, "delta"] = -0.5
    s = summarize(df).set_index("edit_id")
    assert s.loc["R", "hit"] and s.loc["R", "target_rank"] == 1.0
    assert s.loc["R", "selectivity"] == 0.5


def test_case_whatif_infeasible_draft_is_skipped(tmp_path):
    from archexsim.poc.case_whatif import WhatIfStore, cmd_draft, cmd_edit, parse_draft

    assert parse_draft('ok {"instruction": "x", "feasible": false, "why_not": "hidden"}')[
        "feasible"] is False
    (tmp_path / "c").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "c" / "b.png")
    probe_cfg = {"images": {"B": {"files": ["b.png"]}}, "probes": []}
    cfg = {"edits": [{"id": "R", "case": "c", "base": "B", "kind": "removal", "aspect": "shape",
                      "target_probes": ["P1"], "expect": "down", "instruction": "x", "court": "q"}]}
    cmd_draft(tmp_path / "c", cfg, probe_cfg, "m",
              asker=lambda m, img, e: {"instruction": "x", "target_visible": False,
                                       "feasible": False, "why_not": "not in view"})
    cmd_edit(tmp_path / "c", cfg, probe_cfg, ["identity"])
    assert WhatIfStore(tmp_path / "c").all() == []


def test_nearest_aspect_ratio():
    from archexsim.editors.openrouter import nearest_aspect_ratio

    assert nearest_aspect_ratio((1600, 900)) == "16:9"
    assert nearest_aspect_ratio((1000, 1000)) == "1:1"
    assert nearest_aspect_ratio((600, 1500)) == "2:3" or nearest_aspect_ratio((600, 1500)) == "9:16"


def test_bundle_with_case_sheets(tmp_path):
    import zipfile

    from archexsim.poc.case_whatif import cmd_edit
    from archexsim.poc.share import bundle

    c = tmp_path / "c"
    c.mkdir()
    Image.new("RGB", (40, 20), (200, 0, 0)).save(c / "a.png")
    Image.new("RGB", (30, 20), (0, 200, 0)).save(c / "b.png")
    probe_cfg = {"images": {"A": {"files": ["a.png"]}, "B": {"files": ["b.png"]}},
                 "probes": [{"case": "c", "a": "A", "b": "B", "id": "P1", "condition": "x",
                             "court": "similar"}]}
    pf = tmp_path / "probe.json"
    pf.write_text(json.dumps(probe_cfg))
    cfg = {"probe_file": str(pf),
           "edits": [{"id": "N", "case": "c", "base": "B", "kind": "null", "aspect": "null",
                      "target_probes": [], "instruction": "same", "court": "-"}]}
    wf = tmp_path / "whatif.json"
    wf.write_text(json.dumps(cfg))
    cmd_edit(c, cfg, probe_cfg, ["identity"])
    z = bundle(tmp_path / "root", tmp_path / "data", sheets=False)
    assert not any(n.startswith("case_sheets/") for n in zipfile.ZipFile(z).namelist())
    z = bundle(tmp_path / "root", tmp_path / "data", sheets=False, case_dir=c,
               whatif_config=wf, probe_file=pf)
    names = zipfile.ZipFile(z).namelist()
    assert "case_sheets/pair_A__B.jpg" in names
    assert "case_sheets/whatif_B__identity.jpg" in names
