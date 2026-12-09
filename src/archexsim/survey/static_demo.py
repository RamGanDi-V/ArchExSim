"""Build a single, self-contained HTML file of the survey demo (no server, nothing sent).

python -m archexsim.survey.static_demo --out survey_demo_static.html

Same screens, flow and sample images as ``archexsim.survey.demo``. Answers stay
in the page's memory only; at the end the page shows how the answers compare
with the answers that are correct by construction (demo only; the real survey
never shows this).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import tempfile
from pathlib import Path

from PIL import Image

from .blocks import item_lookup, load_blocks, load_practice, plan_screens
from .config import SurveyConfig
from .demo import build

STATIC = Path(__file__).parent / "static"

LOCAL_API = r"""
window.LOCAL_API = (() => {
  const D = window.SURVEY_DEMO; let pos = 0; const answers = [];
  return async (path, body) => {
    if (path === "/api/config") return D.config;
    if (path === "/api/start") { pos = 0; answers.length = 0; return {session_id: "demo-" + Date.now(), total: D.screens.length, n_practice: D.config.n_practice}; }
    if (path.startsWith("/api/screen/")) {
      if (pos >= D.screens.length) {
        const scored = answers.filter(a => a.type !== "practice" && a.expected !== null);
        const decided = scored.filter(a => a.choice !== "cant_tell");
        const agree = decided.filter(a => a.choice === String(a.expected)).length;
        return {done: true, completion_code: D.config.completion_code, completion_message: D.config.completion_message,
          demo_summary: `Demo only: ${agree} of ${decided.length} answers (excluding "Can't tell": ${scored.length - decided.length}) match the answer that is correct by construction. The real survey does not show this, and nothing was sent anywhere.`};
      }
      const s = D.screens[pos];
      return {done: false, idx: pos, total: D.screens.length, n_practice: D.config.n_practice, is_practice: s.type === "practice",
        progress: {current: Math.max(0, pos - D.config.n_practice) + 1, of: D.screens.length - D.config.n_practice},
        images: {left: D.images[s.left], ref: D.images[s.ref], right: D.images[s.right]},
        rows: s.rows.map(r => ({cond_id: r.cond_id, text: r.text}))};
    }
    if (path === "/api/answer") {
      const s = D.screens[body.idx];
      if (body.idx !== pos) throw new Error("this screen was already answered");
      for (const r of s.rows) {
        const v = body.choices[r.cond_id];
        const choice = v === "cant_tell" ? "cant_tell" : String(v === "left" ? s.left_cand : 1 - s.left_cand);
        answers.push({type: s.type, expected: r.expected, choice});
      }
      pos += 1; return {ok: true};
    }
    throw new Error("unknown " + path);
  };
})();
"""


def _data_uri(path: Path, long_side: int) -> str:
    img = Image.open(path).convert("RGB")
    s = long_side / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=85)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


def build_static(out: Path, seed: int = 20261209, long_side: int = 800) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        cfg = SurveyConfig.load(build(Path(tmp) / "demo"))
        blk = load_blocks(cfg.blocks_dir)["DEMO"]
        practice = load_practice(cfg.practice_path)
        look = item_lookup(blk, practice)
        screens, images, ids = [], [], {}

        def img(rel: str) -> int:
            if rel not in ids:
                ids[rel] = len(images)
                images.append(_data_uri(cfg.images_dir / rel, long_side))
            return ids[rel]

        for sc in plan_screens(blk, practice, seed, cfg.min_repeat_gap):
            it = look[(sc.item_id, sc.type)]
            conds = {c.cond_id: c for c in it.conditions}
            screens.append({"type": sc.type, "left_cand": sc.left_cand, "ref": img(it.ref),
                            "left": img(it.cand[sc.left_cand]), "right": img(it.cand[1 - sc.left_cand]),
                            "rows": [{"cond_id": c, "text": conds[c].text, "expected": conds[c].expected}
                                     for c in sc.row_order]})
        config = {"title": cfg.title, "consent_markdown": cfg.consent_markdown.replace(
                      "**DEMO VERSION. No real study is running and nothing you enter here is used for research.**",
                      "**DEMO VERSION. No data is collected: this page sends nothing anywhere and forgets your answers when closed.**"),
                  "consent_version": cfg.consent_version, "roles": cfg.roles,
                  "experience_bands": cfg.experience_bands, "row_question": cfg.row_question,
                  "n_practice": len(practice), "completion_code": cfg.completion_code,
                  "completion_message": "Thank you. This was the demo: nothing was saved or sent."}
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    js = (STATIC / "survey.js").read_text(encoding="utf-8")
    # demo build: no localStorage "already done" lock, so it can be tried repeatedly
    for old, new in [('if (LS.get(DONE)) return show("s-already");', ""), ('LS.set(DONE, "1"); ', ""),
                     ("LS.set(SID, sid);", ""), ("let cfg, sid = LS.get(SID)", "let cfg, sid = null")]:
        if old not in js:
            raise RuntimeError(f"survey.js changed; update static_demo.py ({old!r})")
        js = js.replace(old, new)
    data = json.dumps({"config": config, "screens": screens, "images": images}, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    head_extra = ('<meta name="claude:search" content="Interactive demo of an expert survey on building '
                  'facade similarity. A reference facade sits between two candidates, and the participant '
                  'judges for each aspect sentence which candidate is closer, or that they cannot tell. '
                  'Offline demo with drawn sample facades; no answers are collected.">\n'
                  f"<style>\n{css}\n.demo-flag{{background:#fff4d6;color:#6b4e00;font-weight:600;"
                  "text-align:center;padding:6px 12px;font-size:.9rem}</style>")
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', head_extra)
    html = html.replace("<title>Survey</title>", "<title>Facade survey demo</title>")
    html = html.replace('<header class="top">', '<div class="demo-flag">Demo: no data is collected. '
                        "Answers stay in this page and are gone when you close it.</div>\n<header class=\"top\">")
    html = html.replace('<script src="/static/survey.js"></script>',
                        f"<script>window.SURVEY_DEMO={data};</script>\n<script>{LOCAL_API}</script>\n<script>{js}</script>")
    html = html.replace('<meta name="referrer" content="no-referrer">',
                        '<meta name="referrer" content="no-referrer">\n<meta name="color-scheme" content="light">')
    out.write_text(html, encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="survey_demo_static.html")
    a = p.parse_args()
    path = build_static(Path(a.out))
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
