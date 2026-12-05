"""T2: NDVI and simple image features, one row per 512 px crop."""
from __future__ import annotations

import numpy as np

from kezek.data import load_bands, make_label, read_mask


def features(rgb, nir, valid):
    if nir.ndim == 3:
        nir = nir[..., 0]
    r, g, b, n = rgb[..., 0], rgb[..., 1], rgb[..., 2], nir
    ndvi = (n - r) / (n + r + 1e-6)
    v = valid
    gy, gx = np.gradient(g)
    f = {}
    for name, ch in [("r", r), ("g", g), ("b", b), ("nir", n)]:
        f[name + "_mean"] = float(ch[v].mean())
        f[name + "_std"] = float(ch[v].std())
    for p in (10, 50, 90):
        f[f"ndvi_p{p}"] = float(np.percentile(ndvi[v], p))
    f["ndvi_mean"] = float(ndvi[v].mean())
    f["ndvi_std"] = float(ndvi[v].std())
    f["ndvi_low_share"] = float((ndvi[v] < 0.3).mean())
    f["green_texture"] = float(np.abs(gx[v]).mean() + np.abs(gy[v]).mean())
    return f


def _tiles(h, w, size):
    if h <= size * 1.5 and w <= size * 1.5:
        return [(0, 0, w, h)]
    return [(x, y, x + size, y + size)
            for y in range(0, h - size + 1, size) for x in range(0, w - size + 1, size)]


def process_record(rec: dict, targets: list[str], min_share: float, min_valid: float,
                   tile: int = 512) -> list[dict]:
    """Features + label for one record. Field-scale images are cut into tile x tile crops
    named <field>_<x1>-<y1>-<x2>-<y2>, matching the challenge naming."""
    try:
        rgb, nir, valid = load_bands(rec)
    except Exception as e:  # unreadable file: skip, but say so
        return [{"image_id": rec["image_id"], "error": str(e)}]
    label_masks = {c: read_mask(p, valid.shape) for c, p in rec["labels"].items()}
    h, w = valid.shape
    rows = []
    boxes = _tiles(h, w, tile)
    for (x1, y1, x2, y2) in boxes:
        v = valid[y1:y2, x1:x2]
        vshare = float(v.mean())
        if vshare < min_valid:
            continue
        iid = rec["image_id"] if len(boxes) == 1 else f"{rec['field_id']}_{x1}-{y1}-{x2}-{y2}"
        nv = max(int(v.sum()), 1)
        shares = {c: float((m[y1:y2, x1:x2] & v).sum()) / nv for c, m in label_masks.items()}
        row = {"image_id": iid, "field_id": rec["field_id"], "split": rec["split"],
               "src_image": rec["image_id"], "box": f"{x1},{y1},{x2},{y2}",
               "valid_share": vshare, "n_label_files": len(rec["labels"]),
               "label": make_label(shares, targets, min_share)}
        row.update({f"share_{c}": s for c, s in shares.items()})
        row.update(features(rgb[y1:y2, x1:x2], nir[y1:y2, x1:x2], v))
        rows.append(row)
    return rows


__all__ = ["features", "process_record"]
