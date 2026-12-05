"""T2: find images, masks and labels on disk, build labels and the field-level split.

The layout is discovered, not hard-coded, because the 2020 paper release and the
challenge releases differ. Each file's role comes from its folder names:
  .../rgb/<id>.jpg   .../nir/<id>.jpg   .../boundaries/<id>.png   .../masks/<id>.png
  .../labels/<class>/<id>.png
A split folder (train/val/test) in the path wins; otherwise data<year>_splits.json
(field ID -> split) is used. Image IDs start with the field ID: <field>_<x1>-<y1>-<x2>-<y2>.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # field-scale images are large; they are trusted dataset files

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")

# Folder names seen across releases -> canonical class name
CLASS_ALIASES = {
    "drydown": "drydown",
    "nutrient_deficiency": "nutrient_deficiency",
    "weed_cluster": "weed_cluster",
    "water": "water",
    "standing_water": "water",
    "double_plant": "double_plant",
    "planter_skip": "planter_skip",
    "endrow": "endrow",
    "storm_damage": "storm_damage",
    "waterway": "waterway",
    "cloud_shadow": "cloud_shadow",
}


def _role(parts: tuple[str, ...]) -> tuple[str, str | None]:
    # 2020 paper release prefixes folders with "field_": field_labels, field_masks, field_bounds
    low = [p.lower().removeprefix("field_") for p in parts]
    if "labels" in low or "label" in low:
        i = low.index("labels") if "labels" in low else low.index("label")
        if i + 1 < len(low) - 1:  # labels/<class>/<file>
            cls = low[i + 1]
            return "label", CLASS_ALIASES.get(cls, cls)
        return "skip", None
    for key, role in (("rgb", "rgb"), ("nir", "nir"), ("boundaries", "boundary"),
                      ("boundary", "boundary"), ("bounds", "boundary"), ("masks", "mask"), ("mask", "mask")):
        if key in low[:-1]:
            return role, None
    return "skip", None


def field_id(image_id: str) -> str:
    return image_id.split("_")[0]


def load_split_json(root: Path) -> dict[str, str]:
    """Map field ID -> official split from any *splits*.json under root or its parent."""
    out = {}
    for base in (root, root.parent):
        for p in base.glob("*splits*.json"):
            d = json.loads(p.read_text())
            for split, ids in d.items():
                for fid in ids:
                    out[str(fid)] = split
    return out


def discover(root: str | os.PathLike) -> list[dict]:
    """Walk root and return one record per image ID with paths to every role."""
    root = Path(root)
    split_of_field = load_split_json(root)
    recs: dict[tuple[str, str], dict] = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            p = Path(dirpath) / fn
            if p.suffix.lower() not in IMG_EXT:
                continue
            parts = p.relative_to(root).parts
            role, cls = _role(parts)
            if role == "skip":
                continue
            low = [x.lower() for x in parts]
            split = next((s for s in SPLITS if s in low[:-1]), None)
            iid = p.stem
            fid = field_id(iid)
            split = split or split_of_field.get(fid, "unknown")
            r = recs.setdefault((split, iid), {"image_id": iid, "field_id": fid, "split": split,
                                               "labels": {}})
            if role == "label":
                r["labels"][cls] = str(p)
            else:
                r[role] = str(p)
    return [r for r in recs.values() if "rgb" in r]


def read(path: str) -> np.ndarray:
    """Read an image as float32 in [0, 1], whatever its bit depth."""
    im = Image.open(path)
    a = np.asarray(im)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    mx = 65535.0 if a.max() > 255 else 255.0
    return a / mx


def read_mask(path: str | None, shape) -> np.ndarray:
    if path is None:
        return np.ones(shape, dtype=bool)
    m = np.asarray(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return m > 0


def load_bands(rec: dict):
    """Return rgb (H,W,3), nir (H,W), valid (H,W) for one record."""
    rgb = read(rec["rgb"])
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, -1)
    if "nir" in rec:
        nir = read(rec["nir"])
        if nir.ndim == 3:
            nir = nir[..., 0]
    elif rgb.shape[-1] >= 4:  # some releases pack NIR as a 4th channel
        nir = rgb[..., 3]
    else:
        raise ValueError(f"no NIR for {rec['image_id']}")
    rgb = rgb[..., :3]
    shape = rgb.shape[:2]
    valid = read_mask(rec.get("boundary"), shape) & read_mask(rec.get("mask"), shape)
    return rgb, nir, valid


def label_shares(rec: dict, valid: np.ndarray) -> dict[str, float]:
    """Share of the valid area covered by each labelled class."""
    n = max(int(valid.sum()), 1)
    out = {}
    for cls, path in rec["labels"].items():
        m = read_mask(path, valid.shape)
        out[cls] = float((m & valid).sum()) / n
    return out


def make_label(shares: dict[str, float], targets: list[str], min_share: float) -> int:
    return int(any(shares.get(c, 0.0) >= min_share for c in targets))


def assign_splits(df, seed: int = 0):
    """Train = official train. Test = official test if it has labels; otherwise the official
    val fields are shuffled with `seed` and split half/half into val and test.
    Adds column `split` (train/val/test) and keeps `official_split`. One field, one set."""
    import pandas as pd  # noqa: F401
    df = df.copy()
    df["official_split"] = df["split"]
    test_has_labels = (df["official_split"] == "test").any() and \
        df.loc[df["official_split"] == "test", "n_label_files"].sum() > 0
    if test_has_labels:
        df = df[df["official_split"].isin(SPLITS)]
        how = "official train / val / test"
    else:
        df = df[df["official_split"].isin(("train", "val"))].copy()
        fields = np.array(sorted(df.loc[df["official_split"] == "val", "field_id"].unique()))
        rng = np.random.default_rng(seed)
        rng.shuffle(fields)
        test_fields = set(fields[len(fields) // 2:])
        is_val = df["official_split"] == "val"
        df.loc[is_val, "split"] = np.where(df.loc[is_val, "field_id"].isin(test_fields),
                                           "test", "val")
        how = f"official train; official val fields split 50/50 (seed {seed}) into val/test"
    # Hard check: no field in two sets
    per_field = df.groupby("field_id")["split"].nunique()
    assert (per_field == 1).all(), "a field appears in more than one set"
    return df, how
