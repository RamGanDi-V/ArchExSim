"""Server-side CLI: export CSVs, back up the database, validate block files.

python -m archexsim.survey.export --config survey/config.json export --out exports/
python -m archexsim.survey.export --config survey/config.json backup --out backups/   # run daily (cron)
python -m archexsim.survey.export --config survey/config.json validate
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .analysis import judgment_rows, session_flags, to_csv
from .blocks import load_blocks, load_practice, plan_screens
from .config import SurveyConfig
from .store import SurveyStore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--out", required=True)
    sub.add_parser("validate")
    a = p.parse_args()
    cfg = SurveyConfig.load(a.config)
    blocks = load_blocks(cfg.blocks_dir)
    practice = load_practice(cfg.practice_path)

    if a.cmd == "validate":
        missing = set()
        for blk in blocks.values():
            items = blk.items + practice
            for it in items:
                for rel in [it.ref, *it.cand]:
                    if not (cfg.images_dir / rel).is_file():
                        missing.add(rel)
            for seed in range(50):  # repeats must be placeable for many seeds
                plan_screens(blk, practice, seed, cfg.min_repeat_gap)
            n = {t: sum(i.type == t for i in blk.items) for t in ("main", "sentinel", "repeat")}
            print(f"{blk.block_id} {blk.version}: {n}, screens={sum(n.values())}")
        print(f"practice screens: {len(practice)}")
        if missing:
            raise SystemExit(f"missing images ({len(missing)}): {sorted(missing)[:10]}")
        print("OK")
        return

    store = SurveyStore(cfg.db_path)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    if a.cmd == "backup":
        dest = out / f"survey_{stamp}.db"
        store.backup(dest)
        print(f"backup -> {dest}")
    else:
        rows = judgment_rows(store, blocks, practice)
        (out / f"judgments_{stamp}.csv").write_text(to_csv(rows), encoding="utf-8")
        (out / f"sessions_{stamp}.csv").write_text(to_csv(session_flags(rows, store)), encoding="utf-8")
        print(f"exported {len(rows)} judgments -> {out}")


if __name__ == "__main__":
    main()
