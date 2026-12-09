import base64

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from archexsim.survey.app import create_app  # noqa: E402
from archexsim.survey.blocks import load_blocks, plan_screens  # noqa: E402
from archexsim.survey.config import SurveyConfig  # noqa: E402
from archexsim.survey.demo import build  # noqa: E402


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHEXSIM_SURVEY_ADMIN_PASSWORD", "pw")
    return SurveyConfig.load(build(tmp_path / "demo"))


def test_repeats_are_spaced_and_swapped(cfg):
    blk = load_blocks(cfg.blocks_dir)["DEMO"]
    for seed in range(30):
        sc = plan_screens(blk, [], seed, min_gap=4)
        assert len(sc) == 14
        for r in [s for s in sc if s.type == "repeat"]:
            o = next(s for s in sc if s.item_id == r.item_id and s.type == "main")
            assert r.idx - o.idx > 4 and r.left_cand == 1 - o.left_cand


def test_full_session_no_leaks_and_export(cfg):
    c = TestClient(create_app(cfg))
    assert c.post("/api/start", json={"consent": False}).status_code == 400
    r = c.post("/api/start", json={"consent": True, "role": "Architecture student",
                                   "experience": "nonsense", "viewport_width": 1400}).json()
    sid = r["session_id"]
    assert r["total"] == 16 and r["n_practice"] == 2
    n = 0
    while True:
        s = c.get(f"/api/screen/{sid}").json()
        if s["done"]:
            assert s["completion_code"] == "DEMO-0000"
            break
        text = str(s)
        assert "expected" not in text and ".webp" not in text and "item_id" not in text
        assert c.get(s["images"]["ref"]).status_code == 200
        choices = {row["cond_id"]: "left" for row in s["rows"]}
        assert c.post("/api/answer", json={"session_id": sid, "idx": s["idx"], "choices": {}}).status_code == 400
        assert c.post("/api/answer", json={"session_id": sid, "idx": s["idx"], "choices": choices,
                                           "dwell_ms": 5000}).status_code == 200
        # no going back
        assert c.post("/api/answer", json={"session_id": sid, "idx": s["idx"], "choices": choices}).status_code == 409
        n += 1
    assert n == 16
    assert c.get("/admin/judgments.csv").status_code == 401
    auth = {"Authorization": "Basic " + base64.b64encode(b"admin:pw").decode()}
    j = c.get("/admin/judgments.csv", headers=auth).text
    assert j.count("\n") == 1 + 16 * 3
    sess = c.get("/admin/sessions.csv", headers=auth).text
    assert "medium" in sess and "Architecture student" in sess and "nonsense" not in sess
