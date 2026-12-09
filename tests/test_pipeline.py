import json

import numpy as np
from PIL import Image

from archexsim.anchors import Anchor, AnchorStore
from archexsim.editors.openrouter import OpenRouterEditor
from archexsim.imageutils import composite_with_mask
from archexsim.pairs import PairStore
from archexsim.pipeline import make_pair


def _img(color=(120, 80, 40), size=(64, 48)):
    return Image.new("RGB", size, color)


def test_anchor_and_null_pair_roundtrip(tmp_path):
    anchors = AnchorStore(tmp_path)
    a = anchors.add(_img(), Anchor(id="a1", path="", license="CC BY 4.0", source_url="u"))
    assert anchors.get("a1").public_ok
    store = PairStore(tmp_path)
    rec, out = make_pair(store, a, anchors.load_image(a), "identity (test)", "null", "")
    assert rec.is_null_edit and rec.anchor_license == "CC BY 4.0"
    assert (tmp_path / rec.edited_path).exists()
    store.update(rec.pair_id, status="accepted")
    recs = store.all()
    assert len(recs) == 1 and recs[0].status == "accepted"
    # every line is valid json
    for line in (tmp_path / "pairs.jsonl").read_text().splitlines():
        json.loads(line)


def test_mask_composite_keeps_outside_pixels():
    orig, edited = _img((0, 0, 0)), _img((255, 255, 255))
    mask = Image.new("L", orig.size, 0)
    mask.paste(255, (10, 10, 20, 20))
    out = np.asarray(composite_with_mask(orig, edited, mask))
    assert out[0, 0].tolist() == [0, 0, 0]
    assert out[15, 15].tolist() == [255, 255, 255]


def test_openrouter_payload_and_eval_only(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    ed = OpenRouterEditor(model="google/test-model")
    ok, why = ed.available()
    assert not ok and "OPENROUTER_API_KEY" in why
    p = ed.build_payload(_img(), "change", Image.new("L", (64, 48), 255), 3)
    assert p["model"] == "google/test-model" and p["seed"] == 3
    assert p["input_references"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "markup" in p
    assert "api_key" not in json.dumps(p).lower()
