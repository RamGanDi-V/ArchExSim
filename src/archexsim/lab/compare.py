"""Expression-level comparison for the lab UI: two facade images + several criterion sentences
-> one similarity per (method, criterion), side by side, and a record of every run.

This is the logic behind the "표현 단위 비교" tab (``apps/lab.py``). It reuses the PoC methods
(``archexsim.poc.embedders.build_methods``), so a number seen in the UI is the number the PoC
scripts would give for the same images, criterion and method.

Reading the numbers: raw cosine ranges differ a lot between methods (DIOR moves by ~0.01), so
the table also shows, per method, the rank of each criterion for this pair, and, when reference
images are given, B's rank among {B} + references by similarity to A under the same criterion
(rank 1 = B is the closest to A on that criterion).

Records: every run appends one line to ``<lab dir>/compare_runs.jsonl`` with the inputs (image
sha256 + where it came from), the methods with their model ids, every score, teacher
descriptions when available, timings and the git commit. Uploaded images are stored once by
hash under ``<lab dir>/images/``. The lab dir is ``$ARCHEXSIM_LAB_DIR``, else
``$ARCHEXSIM_CASE_DIR/lab`` (private) when a case folder is set, else ``<data dir>/lab``.
Nothing is written into the repository.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from ..poc.embedders import Method, build_methods

# key -> (label shown in the UI, where it runs, uses the criterion sentence)
METHODS: dict[str, tuple[str, str, bool]] = {
    "dior-q3-2b": ("DIOR · Qwen3-VL-2B", "GPU ~5 GB", True),
    "dior-q3-2b-attr": ("DIOR 속성 분할 · Qwen3-VL-2B", "GPU ~5 GB", True),
    "dior-q3-2b-mid": ("DIOR 중간층 · Qwen3-VL-2B", "GPU ~5 GB", True),
    "dior": ("DIOR · Qwen2.5-VL-7B", "GPU ≥16 GB (Colab)", True),
    "teacher-ask": ("teacher-ask (서술 후 비교)", "API + 텍스트 임베더", True),
    "siglip2+textgap": ("SigLIP2 + 텍스트 간격", "GPU/CPU", True),
    "clip+textgap": ("CLIP + 텍스트 간격", "GPU/CPU", True),
    "dinov2": ("DINOv2 (조건 없음)", "GPU/CPU", False),
    "siglip2": ("SigLIP2 (조건 없음)", "GPU/CPU", False),
    "clip": ("CLIP (조건 없음)", "GPU/CPU", False),
    "sscd": ("SSCD 복제 탐지 (조건 없음)", "GPU/CPU", False),
    "crop-dinov2": ("먼저 짚고 비교: Qwen3-VL-2B 박스 → DINOv2", "GPU ~5 GB", True),
    "mllm-score-q3-2b": ("MLLM 직접 점수 (1-7) · Qwen3-VL-2B", "GPU ~5 GB", True),
    "read-yes-q3-2b": ("먼저 읽고 비교: Qwen3-VL-2B 특징 유무 (둘 다 있나)", "GPU ~5 GB / CPU 느림", True),
    "read-siglip2": ("먼저 읽고 비교: SigLIP2 특징 유무 (둘 다 있나)", "GPU/CPU", True),
}
# methods not in archexsim.poc.embedders: key -> zero-argument factory
FACTORIES: dict = {}


def register(key: str, label: str, runs_on: str, uses_condition: bool, factory) -> None:
    """Add a method to the lab's checkbox list. ``factory()`` returns a poc ``Method``."""
    METHODS[key] = (label, runs_on, uses_condition)
    FACTORIES[key] = factory
DEFAULT_METHODS = ["dior-q3-2b", "dinov2"]
WHOLE = "(전체 · 조건 없음)"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def lab_dir() -> Path:
    if os.environ.get("ARCHEXSIM_LAB_DIR"):
        d = Path(os.environ["ARCHEXSIM_LAB_DIR"])
    elif os.environ.get("ARCHEXSIM_CASE_DIR"):
        d = Path(os.environ["ARCHEXSIM_CASE_DIR"]) / "lab"
    else:
        d = Path(os.environ.get("ARCHEXSIM_DATA_DIR", "./data")) / "lab"
    d.mkdir(parents=True, exist_ok=True)
    return d


def image_id(img: Image.Image) -> str:
    """Content hash of the RGB pixels (same picture -> same id, wherever it came from)."""
    rgb = img.convert("RGB")
    return hashlib.sha256(rgb.tobytes() + f"{rgb.size}".encode()).hexdigest()[:16]


def store_image(img: Image.Image) -> str:
    """Keep a copy under <lab dir>/images/<id>.png; return the id."""
    iid = image_id(img)
    p = lab_dir() / "images" / f"{iid}.png"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        p.write_bytes(buf.getvalue())
    return iid


def load_image(iid: str) -> Image.Image:
    return Image.open(lab_dir() / "images" / f"{iid}.png").convert("RGB")


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def cond_id(text: str) -> str:
    return "c_" + hashlib.sha1(text.encode()).hexdigest()[:10]


def parse_criteria(text: str) -> list[str]:
    """One criterion per line; blank lines and '#' comments dropped, duplicates removed."""
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and line not in out:
            out.append(line)
    return out


@dataclass
class Row:
    method: str
    criterion: str          # WHOLE for methods that ignore the sentence
    score: float
    crit_rank: int | None   # rank of this criterion among the pair's criteria (1 = most similar)
    b_rank: int | None      # B's rank among {B} + references (1 = closest to A), if references
    n_pool: int | None
    evidence_a: str | None = None  # teacher descriptions
    evidence_b: str | None = None


@dataclass
class RunRecord:
    run_id: str
    created: str
    a: dict
    b: dict
    references: list[dict]
    criteria: list[str]
    methods: list[dict]
    rows: list[dict]
    errors: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    note: str = ""
    commit: str | None = None
    kind: str = "compare"


class Lab:
    """Keeps method objects (and their embedding caches) alive between runs. Only one GPU model is
    kept loaded at a time unless ``keep_loaded`` is set, so a 6 GB card can switch methods."""

    def __init__(self, keep_loaded: bool = False, factory=None):
        self.keep_loaded = keep_loaded
        self.factory = factory or default_factory
        self.methods: dict[str, Method] = {}
        self.loaded: str | None = None

    def method(self, key: str) -> Method:
        if key not in self.methods:
            self.methods[key] = self.factory([key])[0]
        if not self.keep_loaded and self.loaded not in (None, key) and self.loaded in self.methods:
            self.methods[self.loaded].unload()
        self.loaded = key
        return self.methods[key]

    def compare(self, a: Image.Image, b: Image.Image, criteria: list[str], methods: list[str],
                references: list[Image.Image] | None = None, sources: dict | None = None,
                note: str = "", progress=None) -> RunRecord:
        if not methods:
            raise ValueError("pick at least one method")
        references = references or []
        sources = sources or {}
        ids = {"A": store_image(a), "B": store_image(b)}
        ref_ids = [store_image(r) for r in references]
        images = {ids["A"]: a.convert("RGB"), ids["B"]: b.convert("RGB")}
        images.update({i: r.convert("RGB") for i, r in zip(ref_ids, references)})
        conds = {cond_id(c): c for c in criteria}
        conds[""] = ""
        pool = [ids["B"]] + [r for r in ref_ids if r not in (ids["A"], ids["B"])]

        rows: list[Row] = []
        errors, seconds, meta = {}, {}, []
        for k, key in enumerate(methods):
            if progress:
                progress(k / len(methods), desc=METHODS.get(key, (key,))[0])
            t0 = time.time()
            try:
                m = self.method(key)
                uses = bool(getattr(m, "uses_condition", False))
                cids = [cond_id(c) for c in criteria] if uses else [""]
                if uses and not criteria:
                    raise ValueError("this method needs at least one criterion sentence")
                m.set_inputs(images, conds)
                m.prepare({(i, c) for i in [ids["A"], *pool] for c in cids})
                scores = [m.sim(ids["A"], ids["B"], c) for c in cids]
                order = np.argsort(-np.asarray(scores), kind="stable")
                crank = {int(j): r + 1 for r, j in enumerate(order)} if len(cids) > 1 else {}
                for j, c in enumerate(cids):
                    b_rank = None
                    if len(pool) > 1:
                        sims = [m.sim(ids["A"], p, c) for p in pool]
                        b_rank = 1 + sum(s > sims[0] for s in sims[1:])
                    ev_a = ev_b = None
                    text = getattr(m, "text", None)
                    if isinstance(text, dict) and c:
                        ev_a = text.get((ids["A"], conds[c]))
                        ev_b = text.get((ids["B"], conds[c]))
                    rows.append(Row(key, conds[c] if c else WHOLE, float(scores[j]), crank.get(j), b_rank,
                                    len(pool) if len(pool) > 1 else None, ev_a, ev_b))
                meta.append({"key": key, "name": getattr(m, "name", key),
                             "model_id": getattr(m, "model_id", None) or getattr(m, "model", None),
                             "uses_condition": uses})
            except Exception as e:  # noqa: BLE001  one failing method must not hide the others
                msg = f"{type(e).__name__}: {e}"
                errors[key] = msg if len(msg) <= 600 else msg[:200] + " … " + msg[-400:]
            seconds[key] = round(time.time() - t0, 2)

        rec = RunRecord(
            run_id=datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4], created=now(),
            a={"id": ids["A"], **sources.get("A", {})}, b={"id": ids["B"], **sources.get("B", {})},
            references=[{"id": r} for r in ref_ids], criteria=criteria, methods=meta,
            rows=[asdict(r) for r in rows], errors=errors, seconds=seconds, note=note, commit=git_commit())
        append_run(rec)
        return rec


def runs_path() -> Path:
    return lab_dir() / "compare_runs.jsonl"


def append_run(rec: RunRecord) -> None:
    with open(runs_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


def read_runs() -> list[dict]:
    p = runs_path()
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def table(rec: dict) -> list[list]:
    """Rows for the UI: criterion, method, score, criterion rank, B rank among references."""
    out = []
    for r in rec["rows"]:
        out.append([r["criterion"], METHODS.get(r["method"], (r["method"],))[0], round(r["score"], 4),
                    r["crit_rank"] if r["crit_rank"] is not None else "",
                    f"{r['b_rank']}/{r['n_pool']}" if r.get("b_rank") else ""])
    return out


TABLE_HEADERS = ["기준 문장", "방법", "유사도 (raw)", "이 쌍에서 문장 순위", "참조 중 B 순위"]


class FakeMethod(Method):
    """Deterministic stand-in (no weights) so the UI and tests run anywhere: cosine of hashed
    pixel statistics, shifted by a hash of the criterion."""

    name = "fake"
    uses_condition = True
    model_id = "fake"

    def prepare(self, needed):
        pass

    def _vec(self, iid: str, cond: str) -> np.ndarray:
        img = np.asarray(self.images[iid].resize((8, 8))).astype(np.float32).ravel() / 255.0
        rng = np.random.default_rng(int(hashlib.sha1(cond.encode()).hexdigest()[:8], 16))
        v = img * rng.uniform(0.5, 1.5, img.shape)
        return v / max(1e-8, float(np.linalg.norm(v)))

    def sim(self, a, b, cond):
        return float(self._vec(a, cond) @ self._vec(b, cond))


def default_factory(names):
    return [FACTORIES[n]() if n in FACTORIES else build_methods([n])[0] for n in names]


def _register_builtin() -> None:
    from .methods import SSCD, CropDino, MllmScore
    from .readthen import ReadSigLIP2, ReadYesQwen

    FACTORIES["sscd"] = SSCD
    FACTORIES["crop-dinov2"] = CropDino
    FACTORIES["mllm-score-q3-2b"] = MllmScore
    FACTORIES["read-yes-q3-2b"] = ReadYesQwen
    FACTORIES["read-siglip2"] = ReadSigLIP2
    FACTORIES["fake"] = FakeMethod


_register_builtin()
if os.environ.get("ARCHEXSIM_LAB_FAKE"):  # test stand-in, shown only when asked for
    METHODS["fake"] = ("fake (테스트용, 모델 없음)", "CPU", True)


def pivot(rec: dict, value: str = "score") -> tuple[list[str], list[list]]:
    """Criterion x method grid (``value`` = "score" or "crit_rank" or "b_rank") for one run."""
    methods = list(dict.fromkeys(r["method"] for r in rec["rows"]))
    crits = list(dict.fromkeys(r["criterion"] for r in rec["rows"] if r["criterion"] != WHOLE))
    has_whole = any(r["criterion"] == WHOLE for r in rec["rows"])
    cell = {(r["criterion"], r["method"]): r for r in rec["rows"]}
    rows = []
    for c in ([WHOLE] if has_whole else []) + crits:
        line = [c]
        for m in methods:
            r = cell.get((c, m))
            v = "" if r is None else r[value]
            if value == "score" and v != "":
                v = round(v, 4)
            if value == "b_rank" and v not in ("", None):
                v = f"{v}/{r['n_pool']}"
            line.append("" if v is None else v)
        rows.append(line)
    return ["기준 문장"] + [METHODS.get(m, (m,))[0] for m in methods], rows


def evidence_md(rec: dict) -> str:
    parts = []
    for r in rec["rows"]:
        if r.get("evidence_a") or r.get("evidence_b"):
            label = METHODS.get(r["method"], (r["method"],))[0]
            parts.append(f"**{label}** · _{r['criterion']}_\n- A: {r.get('evidence_a') or '-'}\n"
                         f"- B: {r.get('evidence_b') or '-'}")
    return "\n\n".join(parts) or "근거 텍스트가 있는 방법(teacher-ask, 먼저 짚고 비교)을 켜면 여기에 보여요."


def runs_table(runs: list[dict]) -> list[list]:
    out = []
    for r in reversed(runs):
        best = []
        for m in dict.fromkeys(x["method"] for x in r["rows"]):
            top = [x for x in r["rows"] if x["method"] == m and x.get("crit_rank") == 1]
            if top:
                best.append(f"{m}: {top[0]['criterion'][:40]}")
        out.append([r["run_id"], r["created"][:16].replace("T", " "), len(r["criteria"]),
                    ", ".join(x["key"] for x in r["methods"]), "; ".join(best),
                    ", ".join(r.get("errors", {})), r.get("note", ""), r.get("colab_job", "")])
    return out


RUNS_HEADERS = ["run_id", "시각 (UTC)", "문장 수", "방법", "가장 닮은 문장 (방법별)", "오류", "메모", "Colab 작업"]
