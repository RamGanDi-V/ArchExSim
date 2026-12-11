"""CPU smoke test of archexsim.adapt (no GPU, no Drive).

    python scripts/adapt_smoke.py            # tiny random Qwen3-VL: training loop, adapter save/load, gain
    python scripts/adapt_smoke.py --real     # also 2 steps on the real Qwen3-VL-2B (slow on CPU, ~5 GB RAM)

Makes fake v5 runs (descriptions.jsonl) and random images in a temp folder.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from archexsim.condenc.data import CATEGORIES  # noqa: E402


def fake_runs(root: Path, n: int = 24) -> tuple[Path, Path]:
    imgs, runs = root / "imgs", root / "runs" / "full-fake"
    imgs.mkdir(parents=True)
    runs.mkdir(parents=True)
    rng = np.random.default_rng(0)
    with open(runs / "descriptions.jsonl", "w") as f:
        for i in range(n):
            name = f"P{i // 2}_{i}.jpg"
            Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8)).save(imgs / name)
            cats = {c: {lv: f"The {c.replace('_', ' ')} of image {i} at level {lv} is plain."
                        for lv in ("L1", "L2", "L3")} for c in CATEGORIES if c != "composition"}
            f.write(json.dumps({"image_path": name, "project": f"P{i // 2}", "status": "ok",
                                "model": "fake", "description": {"categories": cats,
                                "composition": {"L1": "a", "L2": "b", "L3": "c"}}}) + "\n")
    return runs.parent, imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    import torch

    from archexsim.adapt import train
    from archexsim.adapt.lora import add_lora, adapter_state, load_adapter_state, read_adapter, set_gain

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        runs, imgs = fake_runs(td)
        out = td / "adapter"
        s = train.main(["--runs-dir", str(runs), "--images", str(imgs), "--cache", str(td / "cache"),
                        "--out", str(out), "--n-images", "8", "--n-val", "2", "--batch", "4",
                        "--max-steps", "3", "--log-every", "1", "--lr", "5e-3", "--tiny",
                        "--long-side", "128"])
        assert (out / "adapter.safetensors").exists() and s["steps"] == 3
        cfg, state = read_adapter(out)
        assert any(v.abs().sum() > 0 for k, v in state.items() if k.endswith(".B")), "B stayed zero"

        # gain 0 must give exactly the original model; gain 1 must differ; load round trip
        model, proc = train.load_model(cfg["base_model"], tiny=True)
        from archexsim.adapt.data import Example
        e = Example("x", "openings", "L1", "Describe the windows of this building in one sentence.", "Two rows.")
        img = Image.fromarray(np.full((96, 128, 3), 120, np.uint8))
        enc = train.encode(proc, [e], [img], "cpu")
        with torch.no_grad():
            ref = model(**enc).logits
        add_lora(model, cfg["lora_r"], cfg["lora_alpha"], cfg["blocks"])
        load_adapter_state(model, state)
        set_gain(model, 0.0)
        with torch.no_grad():
            g0 = model(**enc).logits
            set_gain(model, 1.0)
            g1 = model(**enc).logits
        assert torch.equal(ref, g0), "gain 0 is not the original model"
        assert not torch.allclose(ref, g1), "adapter has no effect"
        assert set(adapter_state(model)) == set(state)
        n_lab = int((enc["labels"] != -100).sum())
        print(f"[smoke] tiny OK: {s}; labelled tokens {n_lab}")

        if a.real:
            out2 = td / "adapter_real"
            s2 = train.main(["--runs-dir", str(runs), "--images", str(imgs), "--cache", str(td / "cache"),
                             "--out", str(out2), "--n-images", "4", "--n-val", "2", "--batch", "2",
                             "--max-steps", "2", "--log-every", "1", "--long-side", "256", "--grad-ckpt"])
            print(f"[smoke] real 2B OK: {s2}")
            print(f"ADAPTER_DIR={out2}")
            import shutil
            keep = Path("/tmp/adapt_smoke_real")
            shutil.rmtree(keep, ignore_errors=True)
            shutil.copytree(out2, keep)
            print(f"copied to {keep}")


if __name__ == "__main__":
    main()
