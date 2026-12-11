import json

import numpy as np
import pytest
from PIL import Image

from archexsim.lab import colab, compare
from archexsim.lab.methods import CropDino, crop, parse_box
from archexsim.poc.embedders import Method


def _img(seed, size=(64, 48)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (*size[::-1], 3), dtype=np.uint8))


class Whole(Method):
    """Unconditioned stand-in: mean colour distance."""
    name = "whole"

    def prepare(self, needed):
        pass

    def sim(self, a, b, cond):
        ma = np.asarray(self.images[a]).mean((0, 1))
        mb = np.asarray(self.images[b]).mean((0, 1))
        return float(1 - np.abs(ma - mb).sum() / 765)


class Boom(Method):
    name = "boom"

    def prepare(self, needed):
        raise RuntimeError("no GPU")

    def sim(self, a, b, cond):
        return 0.0


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHEXSIM_LAB_DIR", str(tmp_path / "lab"))
    table = {"fake": compare.FakeMethod, "whole": Whole, "boom": Boom}
    return compare.Lab(factory=lambda names: [table[n]() for n in names])


def test_parse_criteria():
    assert compare.parse_criteria("a\n\n# x\nb\na\n") == ["a", "b"]


def test_compare_grid_ranks_record(lab):
    a, b = _img(1), _img(2)
    refs = [_img(3), _img(4)]
    rec = lab.compare(a, b, ["upper mass", "window rhythm", "material"], ["fake", "whole", "boom"], refs,
                      {"A": {"from": "upload"}}, note="t")
    rows = [r for r in rec.rows if r["method"] == "fake"]
    assert len(rows) == 3 and sorted(r["crit_rank"] for r in rows) == [1, 2, 3]
    assert all(r["n_pool"] == 3 and 1 <= r["b_rank"] <= 3 for r in rows)
    whole = [r for r in rec.rows if r["method"] == "whole"]
    assert len(whole) == 1 and whole[0]["criterion"] == compare.WHOLE
    assert "boom" in rec.errors and "no GPU" in rec.errors["boom"]
    # record written, images stored by hash, reloadable
    runs = compare.read_runs()
    assert runs[-1]["run_id"] == rec.run_id and runs[-1]["note"] == "t"
    assert compare.load_image(rec.a["id"]).size == a.size
    h, grid = compare.pivot(runs[-1])
    assert h[0] == "기준 문장" and grid[0][0] == compare.WHOLE and len(grid) == 4
    assert compare.runs_table(runs)[0][0] == rec.run_id


def test_same_image_scores_one_and_cache_reused(lab):
    a = _img(5)
    rec = lab.compare(a, a.copy(), ["x"], ["fake"])
    assert rec.rows[0]["score"] == pytest.approx(1.0)
    m1 = lab.methods["fake"]
    lab.compare(a, _img(6), ["x"], ["fake"])
    assert lab.methods["fake"] is m1


def test_unload_previous_method(lab):
    calls = []
    lab.compare(_img(1), _img(2), ["x"], ["fake"])
    lab.methods["fake"].unload = lambda: calls.append("fake")
    lab.compare(_img(1), _img(2), ["x"], ["whole"])
    assert calls == ["fake"]


def test_parse_box_and_crop():
    assert parse_box('{"bbox_2d": [100, 200, 600, 900]}') == pytest.approx((0.1, 0.2, 0.6, 0.9))
    assert parse_box("[600, 900, 100, 200]") == pytest.approx((0.1, 0.2, 0.6, 0.9))
    assert parse_box("no box") is None and parse_box("[1, 1, 2, 2]") is None
    assert crop(_img(1, (100, 50)), (0.1, 0.2, 0.6, 0.9)).size == (50, 35)


def test_crop_dino_uses_boxes():
    class D(Whole):
        def unload(self):
            pass

    m = CropDino(locate=lambda img, c: '{"bbox_2d": [0, 0, 500, 500]}', dino=D())
    a, b = _img(1), _img(2)
    m.set_inputs({"a": a, "b": b}, {"c1": "upper mass"})
    m.prepare({("a", "c1"), ("b", "c1")})
    assert 0 <= m.sim("a", "b", "c1") <= 1
    assert m.text[("a", "upper mass")].startswith("box (0.0, 0.0, 0.5, 0.5)")


def test_colab_send_collect_run(lab, tmp_path, monkeypatch):
    runner = tmp_path / "runner"
    jid = colab.send(_img(1), _img(2), ["upper mass"], ["fake"], [_img(3)], note="n", runner=runner, ref="br")
    job = json.loads((runner / "jobs" / f"{jid}.json").read_text())
    assert job["ref"] == "br" and job["cmd"].endswith(f"inputs/{jid}")
    spec = json.loads((runner / "inputs" / jid / "spec.json").read_text())
    assert spec["references"] == ["ref_00.png"]
    assert colab.status(runner) == [{"id": jid, "state": "jobs"}]
    # what the runner does on Colab
    res = runner / "results" / jid
    res.mkdir(parents=True)
    monkeypatch.setenv("ARCHEXSIM_RUNNER_DIR", str(runner))
    monkeypatch.setenv("ARCHEXSIM_RESULT_DIR", str(res))
    monkeypatch.setattr(compare, "default_factory", lambda names: [compare.FakeMethod() for _ in names])
    local_lab = str(tmp_path / "lab")
    colab.run(f"inputs/{jid}")
    assert (res / "compare_runs.jsonl").exists()
    monkeypatch.setenv("ARCHEXSIM_LAB_DIR", local_lab)
    n0 = len(compare.read_runs())
    assert colab.collect(runner) == 1 and colab.collect(runner) == 0
    runs = compare.read_runs()
    assert len(runs) == n0 + 1 and runs[-1]["colab_job"] == jid


def test_mllm_score_both_orders():
    from archexsim.lab.methods import MllmScore

    probs = {True: [0, 0, 0, 0, 0, 0, 1], False: [0, 0, 0, 1, 0, 0, 0]}  # 7 one way, 4 the other
    m = MllmScore(ask=lambda i1, i2, c: probs[i1 is m.images["a"]])
    m.set_inputs({"a": _img(1), "b": _img(2)}, {"c": "mass"})
    assert m.sim("a", "b", "c") == pytest.approx(((7 + 4) / 2 - 1) / 6)
    assert m.sim("b", "a", "c") == m.sim("a", "b", "c")


def test_occlusion_points_at_changed_cell(lab):
    from archexsim.lab import explain

    class Pix(Method):
        """sim = 1 - mean abs pixel difference in the bottom-left quarter only."""
        uses_condition = True

        def prepare(self, needed):
            pass

        def sim(self, a, b, cond):
            xa = np.asarray(self.images[a], dtype=float)
            xb = np.asarray(self.images[b], dtype=float)
            h, w = xa.shape[:2]
            return 1 - np.abs(xa[h // 2:, : w // 2] - xb[h // 2:, : w // 2]).mean() / 255

    a = _img(1, (64, 64))
    heat, base = explain.occlusion(Pix(), a, a.copy(), "x", grid=2)
    assert base == pytest.approx(1.0)
    assert heat[1, 0] > 0 and heat[0, 0] == heat[0, 1] == heat[1, 1] == 0


def test_attention_map_layers_contrast_and_overlap():
    from archexsim.lab import explain

    n_layers, gh, gw = 6, 2, 3
    last = np.ones((n_layers, gh * gw))
    last[:, 0] = 5  # criterion prompt looks at cell 0
    raw = {"last": last, "text": last, "grid": (1, gh, gw)}
    neutral = {"last": np.ones((n_layers, gh * gw)), "text": np.ones((n_layers, gh * gw)), "grid": (1, gh, gw)}
    m = explain.attention_map(raw, "mid", "last", neutral)
    assert m.shape == (gh, gw) and m[0, 0] > 0 and m.ravel()[1:].max() == 0
    mask = Image.new("L", (30, 20), 0)
    mask.paste(255, (0, 0, 10, 10))  # cell (0, 0)
    mo = explain.mask_overlap(m, mask)
    assert mo["share_in_mask"] == pytest.approx(1.0) and mo["lift"] > 5
    ov = explain.overlay(_img(1, (30, 20)), m)
    assert ov.size == (30, 20)


def test_explain_box_and_record(lab, monkeypatch):
    from archexsim.lab import explain
    from archexsim.lab.methods import CropDino

    lab.factory = lambda names: [CropDino(locate=lambda img, c: "[0, 0, 500, 1000]", dino=Whole())]
    r = explain.explain(lab, _img(1), _img(2), "left half", "fake", "box", mask_b=Image.new("L", (64, 48), 255))
    assert r["heat_a"][:, :50].min() == 1 and r["heat_a"][:, 50:].max() == 0
    assert r["mask_overlap_b"]["lift"] == pytest.approx(1.0)
    rec = json.loads((compare.lab_dir() / "explain_runs.jsonl").read_text().splitlines()[-1])
    assert rec["mode"] == "box" and (compare.lab_dir() / rec["heat_files"][0]).exists()


def test_read_yes_grey_calibration_and_min():
    from archexsim.lab.readthen import ReadYesQwen

    grey = Image.new("RGB", (448, 448), (128, 128, 128))
    # grey image gets +2 (yes-bias); photo a +2 (= no evidence), photo b +6
    m = ReadYesQwen(logit=lambda img, q: 2.0 if img.tobytes() == grey.tobytes() else
                    (2.0 if img.size == (64, 48) else 6.0))
    m.set_inputs({"a": _img(1), "b": _img(2, size=(50, 40))}, {"c": "cantilever"})
    m.prepare({("a", "c"), ("b", "c")})
    assert m.p[("a", "cantilever")] == pytest.approx(0.5)
    assert m.p[("b", "cantilever")] == pytest.approx(1 / (1 + np.exp(-4)))
    assert m.sim("a", "b", "c") == m.sim("b", "a", "c") == pytest.approx(0.5)
    assert "보정" in m.text[("b", "cantilever")]


def test_read_siglip2_gap_to_neutral():
    from archexsim.lab.readthen import ReadSigLIP2

    iv = np.array([1.0, 0.0])
    m = ReadSigLIP2(encode=lambda img, texts: (iv, np.array([[0.6, 0.8], [0.5, 0.866]]), 10.0))
    m.set_inputs({"a": _img(1), "b": _img(2)}, {"c": "ribbon windows"})
    m.prepare({("a", "c"), ("b", "c")})
    assert m.sim("a", "b", "c") == pytest.approx(1 / (1 + np.exp(-10 * 0.1)))


def test_read_methods_listed():
    assert {"read-yes-q3-2b", "read-siglip2"} <= set(compare.METHODS) & set(compare.FACTORIES)
