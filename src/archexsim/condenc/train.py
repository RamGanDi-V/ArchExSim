"""Train / evaluate the conditional encoder.

    python -m archexsim.condenc.train encode-text --runs A/descriptions.jsonl B/descriptions.jsonl --out TEXT
    python -m archexsim.condenc.train train --text TEXT --images IMGDIR --out CKPT
    python -m archexsim.condenc.train eval  --text TEXT --images IMGDIR --ckpt CKPT

encode-text embeds every teacher sentence and every condition text once with the frozen
Qwen3-VL-Embedding-2B text side (Matryoshka truncation to --dim, re-normalised), so training
never runs the language model.

Validation metrics (on held-out projects; no human labels):
- cat_acc: for a val image, f(x, c) must pick the image's own category-c sentence among the
  same image's sentences of the other categories. Chance = 1/#categories. cat_acc_null gives
  the same with the condition removed: the gap is how much the encoder USES the condition.
- R@10 per category: sentence -> image retrieval over the val gallery (teacher-circular).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import CATEGORIES, CONDITION_TEXTS, LEVELS, Sentence, index_by_image, load_runs, \
    sample_batch, split_images


# ------------------------------------------------------------------ text embeddings
def embed_texts(texts: list[str], dim: int, batch: int = 64, embedder=None, on_chunk=None):
    from ..poc.embedders import load_qwen3vl_embedder

    m = embedder or load_qwen3vl_embedder()
    out = np.zeros((len(texts), dim), dtype=np.float16)
    for i in range(0, len(texts), batch):
        e = m.process([{"text": t} for t in texts[i:i + batch]])
        e = e.float().cpu().numpy() if hasattr(e, "cpu") else np.asarray(e, dtype=np.float32)
        e = e[:, :dim]
        out[i:i + batch] = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-8)
        if on_chunk:
            on_chunk(i + batch, len(texts))
    return out


def cmd_encode_text(a) -> None:
    from ..poc.embedders import load_qwen3vl_embedder

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sents, project = load_runs(a.runs)
    levels = set(a.levels.split(","))
    sents = [s for s in sents if s.level in levels]
    print(f"[encode-text] {len(sents)} sentences, {len(project)} images, "
          f"teachers {sorted({s.teacher for s in sents})}")
    with open(out / "sentences.jsonl", "w", encoding="utf-8") as f:
        for s in sents:
            f.write(json.dumps(s.__dict__, ensure_ascii=False) + "\n")
    (out / "project.json").write_text(json.dumps(project))
    m = load_qwen3vl_embedder()
    conds = sorted({t for v in CONDITION_TEXTS.values() for t in v})
    np.save(out / "conds.npy", embed_texts(conds, a.dim, a.batch, m))
    (out / "conds.json").write_text(json.dumps(conds, ensure_ascii=False))
    # targets: resumable in chunks of 20k sentences
    part = out / "parts"
    part.mkdir(exist_ok=True)
    t0, step = time.time(), 20000
    for c0 in range(0, len(sents), step):
        p = part / f"{c0:08d}.npy"
        if p.exists():
            continue
        np.save(p, embed_texts([s.text for s in sents[c0:c0 + step]], a.dim, a.batch, m))
        print(f"[encode-text] {min(c0 + step, len(sents))}/{len(sents)} {time.time() - t0:.0f}s",
              flush=True)
    np.save(out / "targets.npy", np.concatenate([np.load(p) for p in sorted(part.glob("*.npy"))]))
    (out / "meta.json").write_text(json.dumps({"dim": a.dim, "n": len(sents),
                                               "embedder": "Qwen/Qwen3-VL-Embedding-2B"}))
    print(f"[encode-text] done -> {out}")


def load_text(text_dir: Path):
    text_dir = Path(text_dir)
    sents = [Sentence(**json.loads(l)) for l in open(text_dir / "sentences.jsonl", encoding="utf-8")]
    targets = np.load(text_dir / "targets.npy", mmap_mode="r")
    conds = json.loads((text_dir / "conds.json").read_text())
    cond_vec = np.load(text_dir / "conds.npy")
    project = json.loads((text_dir / "project.json").read_text())
    assert len(sents) == len(targets), "sentences.jsonl and targets.npy differ in length"
    return sents, targets, {t: cond_vec[i] for i, t in enumerate(conds)}, project


# ------------------------------------------------------------------ image side
class Pixels:
    """Processor output per image, cached for one batch; packs a list of image names."""

    def __init__(self, proc, images_dir: Path, side: int = 256):
        self.proc, self.dir, self.side = proc, Path(images_dir), side

    def one(self, img):
        from PIL import Image

        if not isinstance(img, Image.Image):
            img = Image.open(self.dir / img)
        img = img.convert("RGB").resize((self.side, self.side))
        x = self.proc(images=[img], return_tensors="pt", min_pixels=self.side ** 2,
                      max_pixels=self.side ** 2)
        return x["pixel_values"], x["image_grid_thw"]

    def pack(self, items, cache: dict | None = None):
        import torch

        cache = {} if cache is None else cache
        pv, g = [], []
        for it in items:
            key = it if isinstance(it, str) else id(it)
            if key not in cache:
                cache[key] = self.one(it)
            pv.append(cache[key][0])
            g.append(cache[key][1])
        return torch.cat(pv), torch.cat(g)


def encode(model, pixels: Pixels, items, cond_vecs, device, batch: int = 64):
    """f(x, c) for parallel lists items (image names or PIL images) and cond vectors (None = no
    condition). Returns float32 numpy (N, out_dim)."""
    import torch

    out, cache = [], {}
    dim = next(v for v in cond_vecs if v is not None).shape[-1] if any(
        v is not None for v in cond_vecs) else model.cfg["cond_dim"]
    for i in range(0, len(items), batch):
        pv, g = pixels.pack(items[i:i + batch], cache)
        cv = [v if v is not None else np.zeros(dim, np.float32) for v in cond_vecs[i:i + batch]]
        has = torch.tensor([v is not None for v in cond_vecs[i:i + batch]], device=device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            z = model(pv.to(device), g.to(device), torch.tensor(np.stack(cv), device=device).float(), has)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ evaluation
def evaluate(model, pixels, sents, targets, cond_map, val_images, device, n_max=1000, seed=0):
    rng = random.Random(seed)
    val = sorted(val_images)
    rng.shuffle(val)
    val = val[:n_max]
    idx = index_by_image(sents)
    teacher_of = {im: sorted(idx[im])[0] for im in val if im in idx}
    val = [im for im in val if im in teacher_of]
    cond0 = {c: cond_map[CONDITION_TEXTS[c][0]] for c in CATEGORIES}

    def pick(im, c):
        cand = idx[im][teacher_of[im]].get(c, [])
        l3 = [i for i in cand if sents[i].level == "L3"]
        return (l3 or cand or [None])[0]

    res = {"n_val_images": len(val)}
    for mode in ("cond", "null"):
        items, cvs, keys = [], [], []
        for im in val:
            for c in CATEGORIES:
                if pick(im, c) is not None:
                    items.append(im)
                    cvs.append(cond0[c] if mode == "cond" else None)
                    keys.append((im, c))
        if mode == "null":  # one embedding per image is enough
            seen, it2, cv2, k2 = set(), [], [], []
            for it, cv, k in zip(items, cvs, keys):
                if it not in seen:
                    seen.add(it); it2.append(it); cv2.append(cv); k2.append(k)
            zn = dict(zip(it2, encode(model, pixels, it2, cv2, device)))
            Z = {k: zn[k[0]] for k in keys}
        else:
            Z = dict(zip(keys, encode(model, pixels, items, cvs, device)))
        hits, chance = [], []
        for im in val:
            cats = [c for c in CATEGORIES if (im, c) in Z]
            if len(cats) < 2:
                continue
            T = np.stack([targets[pick(im, c)].astype(np.float32) for c in cats])
            for j, c in enumerate(cats):
                hits.append(int(np.argmax(T @ Z[(im, c)]) == j))
                chance.append(1 / len(cats))
        res[f"cat_acc_{mode}"] = float(np.mean(hits))
        res["cat_acc_chance"] = float(np.mean(chance))
        if mode == "cond":
            rec = {}
            for c in CATEGORIES:
                ims = [im for im in val if (im, c) in Z]
                if len(ims) < 20:
                    continue
                G = np.stack([Z[(im, c)] for im in ims])
                T = np.stack([targets[pick(im, c)].astype(np.float32) for im in ims])
                S = T @ G.T
                rank = (S > S[np.arange(len(ims)), np.arange(len(ims))][:, None]).sum(1) + 1
                rec[c] = float((rank <= 10).mean())
            res["R@10"] = rec
            res["R@10_mean"] = float(np.mean(list(rec.values()))) if rec else None
            res["R@10_chance"] = 10 / max(1, len(val))
    return res


# ------------------------------------------------------------------ training
def cmd_train(a) -> None:
    import torch

    from .model import DEFAULT_BASE, CondEncoder, info_nce, load_vision_tower, save

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sents, targets, cond_map, project = load_text(a.text)
    have = {p.name for p in Path(a.images).iterdir()} if Path(a.images).is_dir() else set()
    images = sorted({s.image for s in sents} & have)
    if not images:
        raise SystemExit(f"no described image found in {a.images}")
    dups = [tuple(x[:2]) for x in json.loads(Path(a.near_dups).read_text())] if a.near_dups else []
    train_im, val_im = split_images(images, project, a.val_frac, dups, a.seed)
    (out / "split.json").write_text(json.dumps({"train": sorted(train_im), "val": sorted(val_im)}))
    idx = index_by_image(sents)
    train_list = sorted(train_im)
    levels = tuple(a.levels.split(","))
    print(f"[train] images train {len(train_im)} val {len(val_im)} | sentences {len(sents)} | {device}")

    vis, proc = load_vision_tower(a.base)
    if a.head_only:  # ring 2: frozen ViT weights AND no condition inside the ViT; only the
        a.lora_r, a.unfreeze_last, a.full_ft = 0, 0, False  # condition-aware pooling head learns
    model = CondEncoder(vis, targets.shape[1], targets.shape[1], a.lora_r, a.lora_alpha,
                        film_blocks=() if a.head_only else None,
                        unfreeze_last=a.unfreeze_last, full_ft=a.full_ft).to(device)
    if a.full_ft or a.unfreeze_last:  # full weights in fp32 for a stable optimizer
        model.vis.float()
    if a.grad_ckpt and hasattr(model.vis, "gradient_checkpointing_enable"):
        model.vis.gradient_checkpointing_enable()
    params = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[train] LoRA layers {model.n_lora} | trainable {n_tr / 1e6:.1f}M of {n_all / 1e6:.0f}M")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps_per_epoch = max(1, len(train_list) // a.n_images)
    total = a.max_steps or steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.05)
    pixels = Pixels(proc, a.images)
    rng = random.Random(a.seed)
    extra = {"base": a.base or DEFAULT_BASE, "text_dir": str(a.text), "levels": levels,
             "n_train_images": len(train_im), "seed": a.seed}
    log = open(out / "train_log.jsonl", "a")
    t0, losses = time.time(), []
    for step in range(1, total + 1):
        model.train()
        batch = sample_batch(train_list, idx, rng, a.n_images, a.cats, a.cond_dropout, levels, sents)
        pv, g = pixels.pack([im for im, _, _ in batch])
        tid = torch.tensor([t for _, _, t in batch])
        has = torch.tensor([c != "" for _, c, _ in batch], device=device)
        cv = torch.tensor(np.stack([cond_map[c] if c else np.zeros(targets.shape[1], np.float16)
                                    for _, c, _ in batch]).astype(np.float32), device=device)
        tv = torch.tensor(np.stack([targets[t] for t in tid.tolist()]).astype(np.float32), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            z = model(pv.to(device), g.to(device), cv, has)
        loss = info_nce(z.float(), tv, model.logit_scale, (tid[:, None] == tid[None]).to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        losses.append(loss.item())
        if step % a.log_every == 0 or step == total:
            rec = {"step": step, "loss": float(np.mean(losses)), "lr": sched.get_last_lr()[0],
                   "sec": round(time.time() - t0)}
            print(f"[train] {rec}", flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            losses = []
        if step % steps_per_epoch == 0 or step == total:
            save(model, out, {**extra, "step": step})
            model.eval()
            ev = evaluate(model, pixels, sents, targets, cond_map, val_im, device, a.val_images, a.seed)
            ev["step"] = step
            print(f"[eval] {json.dumps(ev)}", flush=True)
            log.write(json.dumps({"eval": ev}) + "\n"); log.flush()
            (out / "eval.json").write_text(json.dumps(ev, indent=2))
    print(f"[train] done -> {out}")


def cmd_eval(a) -> None:
    import torch

    from .model import load

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, proc, cfg = load(a.ckpt, device)
    sents, targets, cond_map, _ = load_text(a.text)
    split = json.loads((Path(a.ckpt) / "split.json").read_text())
    ev = evaluate(model, Pixels(proc, a.images), sents, targets, cond_map, set(split["val"]),
                  device, a.val_images, cfg.get("seed", 0))
    print(json.dumps(ev, indent=2))
    (Path(a.ckpt) / "eval.json").write_text(json.dumps(ev, indent=2))


def write_report(run: Path, ckpt: Path) -> Path:
    """report.md for a training run (so the share bundle picks it up)."""
    run, ckpt = Path(run), Path(ckpt)
    run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ckpt / "config.json").read_text())
    ev = json.loads((ckpt / "eval.json").read_text()) if (ckpt / "eval.json").exists() else {}
    log = [json.loads(l) for l in open(ckpt / "train_log.jsonl")] if (ckpt / "train_log.jsonl").exists() else []
    curve = [r for r in log if "loss" in r]
    lines = ["# Conditional encoder training run", "", "## Config", "", "```json",
             json.dumps(cfg, indent=2), "```", "", "## Validation (held-out projects)", "",
             "cat_acc = picks the image's own category sentence among its other categories' sentences "
             "(chance = cat_acc_chance); cat_acc_null = same with the condition removed. "
             "The gap cond - null is how much the encoder uses the condition.", "", "```json",
             json.dumps(ev, indent=2), "```", "", "## Loss curve (every logged step)", "",
             "| step | loss | sec |", "| --- | --- | --- |",
             *[f"| {r['step']} | {r['loss']:.3f} | {r['sec']} |" for r in curve[:: max(1, len(curve) // 40)]]]
    text = "\n".join(lines)
    (run / "condenc_report.md").write_text(text, encoding="utf-8")
    if not (run / "report.md").exists():  # the share bundle picks the run by its report.md
        (run / "report.md").write_text(text, encoding="utf-8")
    for f in ("eval.json", "train_log.jsonl", "config.json"):
        if (ckpt / f).exists():
            (run / f"condenc_{f}").write_bytes((ckpt / f).read_bytes())
    return run / "condenc_report.md"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    e = sub.add_parser("encode-text")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--dim", type=int, default=1024, help="Matryoshka truncation of the text embedding")
    e.add_argument("--batch", type=int, default=64)
    e.add_argument("--levels", default=",".join(LEVELS))
    t = sub.add_parser("train")
    t.add_argument("--text", required=True)
    t.add_argument("--images", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--base", default="")
    t.add_argument("--near-dups", default="", help="json list of [name_a, name_b, ...] pairs")
    t.add_argument("--val-frac", type=float, default=0.05)
    t.add_argument("--val-images", type=int, default=1000)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--n-images", type=int, default=48)
    t.add_argument("--cats", type=int, default=3, help="categories per image per batch")
    t.add_argument("--levels", default=",".join(LEVELS))
    t.add_argument("--cond-dropout", type=float, default=0.3)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=float, default=32.0)
    t.add_argument("--unfreeze-last", type=int, default=0,
                   help="also train the last N ViT blocks + merger in full")
    t.add_argument("--full-ft", action="store_true", help="train every ViT weight (no LoRA)")
    t.add_argument("--head-only", action="store_true",
                   help="frozen ViT, condition only in the pooling head (baseline for ViT training)")
    t.add_argument("--grad-ckpt", action="store_true")
    t.add_argument("--log-every", type=int, default=25)
    t.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("eval")
    v.add_argument("--text", required=True)
    v.add_argument("--images", required=True)
    v.add_argument("--ckpt", required=True)
    v.add_argument("--val-images", type=int, default=1000)
    a = ap.parse_args()
    {"encode-text": cmd_encode_text, "train": cmd_train, "eval": cmd_eval}[a.step](a)


if __name__ == "__main__":
    main()
