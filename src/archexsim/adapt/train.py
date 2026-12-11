"""Adapt the Qwen3-VL vision tower with LoRA, language-model loss on v5 teacher sentences.

    python -m archexsim.adapt.train --runs-dir RUNS_V5 --images AD_outdoor_imgs --out ADAPTER_DIR \
        --arm crit --n-images 3000 --seed 0

The LLM and the merger stay frozen; gradients flow through the frozen LLM into LoRA on the vision
blocks. Because the loss is the LLM's own next-token loss, the adapted visual tokens stay in the
"language" the frozen LLM reads (unlike a contrastive head on the tower, which can drift away
from it). DIOR is then used unchanged on top (archexsim.adapt.dior_adapted).

Outputs in --out: adapter.safetensors, adapter_config.json (all settings, seed, git commit, data
counts), examples.jsonl (exact training examples), split.json, train_log.jsonl, summary.json.
If ARCHEXSIM_RESULT_DIR is set (Colab runner), summary.json and the logs are copied there too.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-VL-2B-Instruct"


# ------------------------------------------------------------------ data on disk
def find_runs(runs_dir: str | None, runs: list[str] | None) -> list[str]:
    if runs:
        return runs
    found = sorted(glob.glob(os.path.join(runs_dir, "**", "descriptions.jsonl"), recursive=True))
    if not found:
        raise FileNotFoundError(f"no descriptions.jsonl under {runs_dir}")
    return found


def stage_images(src: str, names: set[str], dst: str) -> dict[str, str]:
    """Copy (or extract from imgs_*.tar) only the needed images to fast local disk."""
    os.makedirs(dst, exist_ok=True)
    have = {n for n in names if os.path.exists(os.path.join(dst, n))}
    todo = set(names) - have
    tars = sorted(glob.glob(os.path.join(src, "*.tar")))
    if todo and tars:
        for t in tars:
            with tarfile.open(t) as tf:
                for m in tf.getmembers():
                    b = os.path.basename(m.name)
                    if m.isfile() and b in todo:
                        m.name = b
                        tf.extract(m, dst)
                        todo.discard(b)
            if not todo:
                break
    elif todo:
        for n in sorted(todo):
            p = os.path.join(src, n)
            if not os.path.exists(p):  # images may sit in sub-folders
                hits = glob.glob(os.path.join(src, "**", n), recursive=True)
                p = hits[0] if hits else p
            if os.path.exists(p):
                shutil.copy(p, os.path.join(dst, n))
                todo.discard(n)
    return {n: os.path.join(dst, n) for n in names if n not in todo}


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    except Exception:
        return "?"


# ------------------------------------------------------------------ model
def load_model(model_id: str, tiny: bool = False):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    if tiny:  # random weights, tiny sizes: CPU smoke tests only
        cfg = AutoConfig.from_pretrained(model_id)
        v, t = cfg.vision_config, cfg.text_config
        v.depth, v.hidden_size, v.intermediate_size, v.num_heads = 4, 64, 128, 4
        v.out_hidden_size, v.deepstack_visual_indexes = 64, [1, 2]
        t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
        t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 16
        torch.manual_seed(0)
        model = AutoModelForImageTextToText.from_config(cfg).float()
    else:
        bf16 = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] >= 8
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16 if bf16 else torch.float16,
            device_map="cuda" if torch.cuda.is_available() else "cpu")
    return model, proc


def shrink(img, long_side: int):
    from PIL import Image

    img = img.convert("RGB")
    s = long_side / max(img.size)
    return img if s >= 1 else img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)


def encode(proc, exs, images, device):
    """Chat-formatted batch; labels only on the target sentence (+ end token)."""
    import torch

    tok = proc.tokenizer
    prompts = [proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": e.prompt}]}],
        tokenize=False, add_generation_prompt=True) for e in exs]
    tails = [e.target + "<|im_end|>\n" for e in exs]
    tok.padding_side = "right"
    enc = proc(text=[p + t for p, t in zip(prompts, tails)], images=images, return_tensors="pt",
               padding=True)
    labels = torch.full_like(enc["input_ids"], -100)
    for i, t in enumerate(tails):
        n_t = len(tok(t, add_special_tokens=False)["input_ids"])
        L = int(enc["attention_mask"][i].sum())
        labels[i, L - n_t:L] = enc["input_ids"][i, L - n_t:L]
    enc["labels"] = labels
    return enc.to(device)


def batch_loss(model, proc, exs, paths, long_side, device):
    from PIL import Image

    imgs = [shrink(Image.open(paths[e.image]), long_side) for e in exs]
    return model(**encode(proc, exs, imgs, device)).loss


def val_loss(model, proc, exs, paths, long_side, device, bs):
    import torch

    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(exs), bs):
            chunk = exs[i:i + bs]
            tot += float(batch_loss(model, proc, chunk, paths, long_side, device)) * len(chunk)
            n += len(chunk)
    model.train()
    return tot / max(n, 1)


# ------------------------------------------------------------------ main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--runs-dir", help="folder searched for */descriptions.jsonl (v5 runs)")
    ap.add_argument("--runs", nargs="*", help="explicit descriptions.jsonl files")
    ap.add_argument("--images", required=True, help="AD_outdoor_imgs folder (images or imgs_*.tar)")
    ap.add_argument("--cache", default="/content/adapt_imgs", help="local copy of the used images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", choices=["crit", "generic"], default="crit")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-images", type=int, default=3000)
    ap.add_argument("--cats-per-image", type=int, default=2)
    ap.add_argument("--levels", default="L1,L2")
    ap.add_argument("--n-val", type=int, default=200, help="held-out images for val loss")
    ap.add_argument("--long-side", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--blocks", default="all", help="all | last:K | 0,5,11")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="random tiny model (CPU smoke test)")
    a = ap.parse_args(argv)

    import numpy as np
    import torch

    from ..condenc.data import load_runs, split_images
    from .data import make_examples
    from .lora import add_lora, save_adapter, set_gain

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    runs = find_runs(a.runs_dir, a.runs)
    sents, project = load_runs(runs)
    train_im, val_im = split_images(project.keys(), project, val_frac=0.05, seed=0)
    levels = tuple(a.levels.split(","))
    train_ex = make_examples(sents, sorted(train_im), a.arm, a.n_images, a.cats_per_image,
                             levels, seed=a.seed)
    # val always uses the criterion prompt, so both arms are scored on the same question
    val_ex = make_examples(sents, sorted(val_im), "crit", a.n_val, a.cats_per_image, levels, seed=1000)
    need = {e.image for e in train_ex + val_ex}
    print(f"[adapt] {len(sents)} sentences from {len(runs)} runs; {len(train_ex)} train / "
          f"{len(val_ex)} val examples on {len(need)} images", flush=True)
    paths = stage_images(a.images, need, a.cache)
    miss = len(need) - len(paths)
    if miss:
        print(f"[adapt] WARNING {miss} images not found, their examples are dropped", flush=True)
        train_ex = [e for e in train_ex if e.image in paths]
        val_ex = [e for e in val_ex if e.image in paths]
    if not train_ex:
        raise SystemExit("no training examples with images")
    with open(out / "examples.jsonl", "w", encoding="utf-8") as f:
        for e in train_ex:
            f.write(json.dumps(e.__dict__, ensure_ascii=False) + "\n")
    (out / "split.json").write_text(json.dumps({"val": sorted({e.image for e in val_ex})}))
    print(f"[adapt] images staged in {time.time() - t0:.0f}s", flush=True)

    device = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
    model, proc = load_model(a.model, a.tiny)
    model.to(device)
    names = add_lora(model, a.lora_r, a.lora_alpha, a.blocks)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"[adapt] LoRA on {len(names)} linear layers, {sum(p.numel() for p in params)/1e6:.2f}M "
          f"trainable params, device {device}", flush=True)

    steps_per_epoch = math.ceil(len(train_ex) / a.batch)
    total = a.max_steps or max(1, int(a.epochs * steps_per_epoch) // a.grad_accum)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    log = open(out / "train_log.jsonl", "w")
    set_gain(model, 0.0)
    v0 = val_loss(model, proc, val_ex, paths, a.long_side, device, a.batch)
    set_gain(model, 1.0)
    log.write(json.dumps({"step": 0, "val_loss": v0}) + "\n")
    print(f"[adapt] val loss before {v0:.4f}", flush=True)

    model.train()
    step, micro, run_loss = 0, 0, []
    order = list(range(len(train_ex)))
    rng = random.Random(a.seed)
    while step < total:
        rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            exs = [train_ex[j] for j in order[i:i + a.batch]]
            loss = batch_loss(model, proc, exs, paths, a.long_side, device) / a.grad_accum
            loss.backward()
            run_loss.append(float(loss.detach()) * a.grad_accum)
            micro += 1
            if micro % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == total:
                rec = {"step": step, "loss": float(np.mean(run_loss)), "lr": sched.get_last_lr()[0],
                       "sec": round(time.time() - t0)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"[adapt] {rec}", flush=True)
                run_loss = []
            if step >= total:
                break

    v1 = val_loss(model, proc, val_ex, paths, a.long_side, device, a.batch)
    log.write(json.dumps({"step": step, "val_loss": v1}) + "\n")
    log.close()
    cfg = {"base_model": a.model, "tiny": a.tiny, "arm": a.arm, "lora_r": a.lora_r,
           "lora_alpha": a.lora_alpha, "blocks": a.blocks, "targets": names[:4] + ["..."],
           "n_lora_layers": len(names), "args": vars(a), "runs": runs, "git_commit": git_commit(),
           "n_train_examples": len(train_ex), "n_val_examples": len(val_ex), "steps": step}
    save_adapter(model, out, cfg)
    summary = {"arm": a.arm, "seed": a.seed, "steps": step, "val_loss_before": v0,
               "val_loss_after": v1, "minutes": round((time.time() - t0) / 60, 1), "out": str(out)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    res = os.environ.get("ARCHEXSIM_RESULT_DIR")
    if res:
        dst = Path(res) / f"adapter_{a.arm}_s{a.seed}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("summary.json", "train_log.jsonl", "adapter_config.json"):
            shutil.copy(out / f, dst / f)
    print(f"[adapt] done {summary}", flush=True)
    return summary


if __name__ == "__main__":
    main()
