"""T2: read every image once -> features + labels table, and test thumbnails.
Needs only numpy, pandas, Pillow, PyYAML (no scikit-learn), so it runs anywhere.

    python -m kezek.build --data data/av2017
Writes outputs/table.csv.gz, outputs/table_meta.json, outputs/thumbs/<image_id>.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from kezek import data as D
from kezek.features import process_record

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEFAULT_CFG = {
    "target_classes": ["drydown", "nutrient_deficiency", "weed_cluster", "water"],
    "label_min_share": 0.05,
    "min_valid_share": 0.5,
    "split_seed": 0,
    "train_cap": 15000,
    "tile_px": 512,
}


def load_cfg():
    cfg = dict(DEFAULT_CFG)
    p = ROOT / "config.yaml"
    if p.exists():
        y = yaml.safe_load(p.read_text()) or {}
        for k, v in (y.get("t2") or {}).items():
            cfg[k] = v["value"] if isinstance(v, dict) and "value" in v else v
    return cfg


def _work(args):
    rec, targets, cfg = args
    return process_record(rec, targets, cfg["label_min_share"], cfg["min_valid_share"],
                          cfg["tile_px"])


def _thumb(args):
    rgb_path, box, iid, size = args
    im = Image.open(rgb_path).convert("RGB")
    x1, y1, x2, y2 = map(int, box.split(","))
    if (x1, y1, x2, y2) != (0, 0) + im.size:
        im = im.crop((x1, y1, x2, y2))
    im.resize((size, size), Image.BILINEAR).save(OUT / "thumbs" / f"{iid}.png")


def build_table(data_dir, cfg=None, jobs=None, part=0, nparts=1):
    cfg = cfg or load_cfg()
    recs = D.discover(data_dir)
    if not recs:
        sys.exit(f"No images found under {data_dir}. Run scripts/inspect_data.py on it.")
    classes = sorted({c for r in recs for c in r["labels"]})
    targets = [c for c in cfg["target_classes"] if c in classes]
    print(f"Found {len(recs)} images. Classes on disk: {classes}\nLabel uses: {targets}")
    if not targets:
        sys.exit("None of the target classes exist in this download. Check config.yaml t2.")
    rng = np.random.default_rng(cfg["split_seed"])
    tr = [r for r in recs if r["split"] == "train"]
    rest = [r for r in recs if r["split"] != "train"]
    if len(tr) > cfg["train_cap"]:
        tr = [tr[i] for i in sorted(rng.choice(len(tr), cfg["train_cap"], replace=False))]
        print(f"Train capped to {len(tr)} images (seed {cfg['split_seed']})")
    recs = tr + rest
    if nparts > 1:  # split the work so each part fits in a short session
        recs = recs[part::nparts]
        print(f"Part {part + 1}/{nparts}: {len(recs)} images")
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max_workers=jobs or os.cpu_count()) as ex:
        for i, rr in enumerate(ex.map(_work, [(r, targets, cfg) for r in recs], chunksize=32)):
            rows.extend(rr)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(recs)} images, {time.time() - t0:.0f}s", flush=True)
    errors = [x for x in rows if "error" in x]
    rows = [x for x in rows if "error" not in x]
    print(f"Features for {len(rows)} crops in {time.time() - t0:.0f}s; {len(errors)} unreadable")
    df = pd.DataFrame(rows)
    share_cols = [c for c in df.columns if c.startswith("share_")]
    df[share_cols] = df[share_cols].fillna(0.0)
    return df, recs, {"targets": targets, "classes": classes, "data": str(data_dir),
                      "n_unreadable": len(errors)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/av2017")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--part", type=int, default=None, help="with --nparts: build one part only")
    ap.add_argument("--nparts", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="join the parts, then write thumbnails")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.part is not None:
        df, _, meta = build_table(a.data, jobs=a.jobs, part=a.part, nparts=a.nparts)
        df.to_csv(OUT / f"table_part{a.part}.csv.gz", index=False)
        (OUT / "table_meta.json").write_text(json.dumps(meta, indent=2))
        print(f"Part {a.part} saved ({len(df)} rows)")
        return
    if a.merge:
        parts = sorted(OUT.glob("table_part*.csv.gz"))
        df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        meta = json.loads((OUT / "table_meta.json").read_text())
        recs = D.discover(a.data)
        print(f"Merged {len(parts)} parts: {len(df)} rows")
    else:
        df, recs, meta = build_table(a.data, jobs=a.jobs)
    df.to_csv(OUT / "table.csv.gz", index=False)
    (OUT / "table_meta.json").write_text(json.dumps(meta, indent=2))
    # Thumbnails for every crop that can end up in test (official test, or official val)
    (OUT / "thumbs").mkdir(exist_ok=True)
    rgb_of = {r["image_id"]: r["rgb"] for r in recs}
    has_test = (df["split"] == "test").any() and df.loc[df["split"] == "test", "n_label_files"].sum() > 0
    want = df[df["split"] == ("test" if has_test else "val")]
    want = want[[not (OUT / "thumbs" / f"{i}.png").exists() for i in want["image_id"]]]
    with ProcessPoolExecutor(max_workers=a.jobs or os.cpu_count()) as ex:
        list(ex.map(_thumb, [(rgb_of[s], b, i, 128) for s, b, i in
                             zip(want["src_image"], want["box"], want["image_id"])], chunksize=64))
    print(f"Wrote outputs/table.csv.gz ({len(df)} rows) and {len(want)} thumbnails. DONE")


if __name__ == "__main__":
    main()
