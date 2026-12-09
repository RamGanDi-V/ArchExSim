"""FastAPI app for the expert survey (spec: survey design doc §4.1).

Privacy by construction: no handler reads ``request.client``, headers or
cookies. The browser keeps only the random session id in localStorage (to
resume after a reload and to mark "already done"). Run with access logs off
(``serve.py`` does) and behind an HTTPS proxy that does not log IPs.
"""

from __future__ import annotations

import hmac
import os
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from .analysis import judgment_rows, session_flags, to_csv
from .blocks import item_lookup, load_blocks, load_practice, plan_screens
from .config import SurveyConfig
from .store import AlreadyAnswered, SurveyStore

STATIC = Path(__file__).parent / "static"
CHOICES = {"left", "right", "cant_tell"}


class StartReq(BaseModel):
    consent: bool
    role: str | None = None
    experience: str | None = None
    viewport_width: int | None = None


class AnswerReq(BaseModel):
    session_id: str
    idx: int
    choices: dict[str, str]  # cond_id -> left | right | cant_tell
    dwell_ms: int | None = None


def viewport_bucket(w: int | None) -> str | None:
    if not w:
        return None
    return "small" if w < 1000 else "medium" if w < 1600 else "large"


def create_app(cfg: SurveyConfig) -> FastAPI:
    blocks = load_blocks(cfg.blocks_dir)
    practice = load_practice(cfg.practice_path)
    lookups = {b: item_lookup(blk, practice) for b, blk in blocks.items()}
    store = SurveyStore(cfg.db_path)
    images_root = cfg.images_dir.resolve()
    basic = HTTPBasic()
    app = FastAPI(title=cfg.title, docs_url=None, redoc_url=None, openapi_url=None)

    def admin(creds: HTTPBasicCredentials = Depends(basic)):
        pw = os.environ.get("ARCHEXSIM_SURVEY_ADMIN_PASSWORD", "")
        if not pw or not (hmac.compare_digest(creds.username, "admin")
                          and hmac.compare_digest(creds.password, pw)):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    def get_session(sid: str) -> dict:
        s = store.session(sid)
        if s is None:
            raise HTTPException(404, "unknown session")
        return s

    def item_for(s: dict, screen):
        return lookups[s["block_id"]][(screen.item_id, screen.type)]

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/static/{name}")
    def static(name: str):
        p = (STATIC / name).resolve()
        if p.parent != STATIC.resolve() or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/api/config")
    def config():
        return {"title": cfg.title, "consent_markdown": cfg.consent_markdown,
                "consent_version": cfg.consent_version, "roles": cfg.roles,
                "experience_bands": cfg.experience_bands, "row_question": cfg.row_question,
                "n_practice": len(practice)}

    @app.post("/api/start")
    def start(req: StartReq):
        if req.consent is not True:
            raise HTTPException(400, "consent required")
        role = req.role if req.role in cfg.roles else None          # anything else = no answer
        exp = req.experience if req.experience in cfg.experience_bands else None
        sid = str(uuid.uuid4())
        seed = int(sid.replace("-", "")[:8], 16)
        block_id = store.pick_block(sorted(blocks))
        blk = blocks[block_id]
        screens = plan_screens(blk, practice, seed, cfg.min_repeat_gap)
        store.create(sid, block_id, blk.version, seed, cfg.consent_version, role, exp,
                     viewport_bucket(req.viewport_width), screens)
        return {"session_id": sid, "total": len(screens), "n_practice": len(practice)}

    @app.get("/api/screen/{sid}")
    def next_screen(sid: str):
        s = get_session(sid)
        total = store.n_screens(sid)
        idx = store.next_idx(sid)
        if idx >= total:
            return {"done": True, "completion_code": cfg.completion_code,
                    "completion_message": cfg.completion_message}
        sc = store.screen(sid, idx)
        it = item_for(s, sc)
        conds = {c.cond_id: c for c in it.conditions}
        n_prac = len(practice)
        base = f"/img/{sid}/{idx}"
        # Only what the screen needs: no item ids, types (except practice), file names or answers.
        return {"done": False, "idx": idx, "total": total, "n_practice": n_prac,
                "is_practice": sc.type == "practice",
                "progress": {"current": max(0, idx - n_prac) + 1, "of": total - n_prac},
                "images": {"left": f"{base}/left", "ref": f"{base}/ref", "right": f"{base}/right"},
                "rows": [{"cond_id": cid, "text": conds[cid].text} for cid in sc.row_order]}

    @app.get("/img/{sid}/{idx}/{role}")
    def image(sid: str, idx: int, role: str):
        s = get_session(sid)
        sc = store.screen(sid, idx)
        if sc is None:
            raise HTTPException(404)
        it = item_for(s, sc)
        rel = {"ref": it.ref, "left": it.cand[sc.left_cand], "right": it.cand[1 - sc.left_cand]}.get(role)
        if rel is None:
            raise HTTPException(404)
        p = (images_root / rel).resolve()
        if images_root not in p.parents or not p.is_file():
            raise HTTPException(404)
        return FileResponse(p, headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/answer")
    def answer(req: AnswerReq):
        get_session(req.session_id)
        sc = store.screen(req.session_id, req.idx)
        if sc is None:
            raise HTTPException(404)
        if set(req.choices) != set(sc.row_order) or not set(req.choices.values()) <= CHOICES:
            raise HTTPException(400, "answer every row with left, right or cant_tell")
        # left/right on screen -> candidate index
        mapped = {cid: ("cant_tell" if v == "cant_tell" else
                        str(sc.left_cand if v == "left" else 1 - sc.left_cand))
                  for cid, v in req.choices.items()}
        dwell = None if req.dwell_ms is None else max(0, min(int(req.dwell_ms), 3_600_000))
        try:
            done = store.save_screen(req.session_id, sc, mapped, dwell)
        except AlreadyAnswered:
            raise HTTPException(409, "this screen was already answered or is not next") from None
        return {"ok": True, "done": done}

    @app.get("/admin/judgments.csv", response_class=PlainTextResponse, dependencies=[Depends(admin)])
    def export_judgments():
        return to_csv(judgment_rows(store, blocks, practice))

    @app.get("/admin/sessions.csv", response_class=PlainTextResponse, dependencies=[Depends(admin)])
    def export_sessions():
        return to_csv(session_flags(judgment_rows(store, blocks, practice), store))

    @app.get("/admin/status", dependencies=[Depends(admin)])
    def status():
        return store.rows("SELECT block_id, SUM(completed) AS completed, COUNT(*) AS started "
                          "FROM sessions GROUP BY block_id ORDER BY block_id")

    return app
