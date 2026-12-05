"""T2: NDVI baseline, the model, and the E2 metrics."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

FEATURES = ["r_mean", "r_std", "g_mean", "g_std", "b_mean", "b_std", "nir_mean", "nir_std",
            "ndvi_p10", "ndvi_p50", "ndvi_p90", "ndvi_mean", "ndvi_std", "ndvi_low_share",
            "green_texture"]
FEATURES_V2 = FEATURES  # the 15 v2 features, kept so v2 and v3 can be compared

# v3: look at plants, not soil.
#  - plant-only colour/NIR/NDVI stats (pixels with NDVI > 0.2) and plant_cover
#  - SAVI p10/p50/mean
#  - every feature except plant_cover made field-relative (minus that field's median),
#    so a light or dark field is compared with itself, like the NDVI field_dev baseline.
#  - plus the raw (not field-relative) plant-only and NDVI stats, which do not follow soil
#    brightness: plant pixels are not soil, and NDVI is a ratio, so a brighter soil (same
#    factor on red and NIR) leaves it unchanged. Raw SAVI is NOT kept raw: its +0.5 term
#    makes it move with soil brightness, so SAVI enters field-relative only.
#  Raw colours of the whole crop (r_mean, ...), which follow the soil, are left out.
#  Why the raw stats: with field-relative features only, validation AUC fell to 0.689
#  (drydown often covers a whole field, and the field median removes that). Chosen on
#  validation only (Dec 5, 2026): all-relative 0.689, + raw plant-only 0.816,
#  + raw plant-only and raw NDVI 0.823 (this list), + raw SAVI too 0.823.
PLANT_STATS = [f"plant_{c}_{s}" for c in ("r", "g", "b", "nir", "ndvi") for s in ("mean", "std")]
NDVI_STATS = ["ndvi_p10", "ndvi_p50", "ndvi_p90", "ndvi_mean", "ndvi_std", "ndvi_low_share"]
V3_RAW = (["plant_cover"] + PLANT_STATS + ["savi_p10", "savi_p50", "savi_mean"]
          + NDVI_STATS + ["green_texture"])
FEATURES_V3 = (["plant_cover"] + [c + "_rel" for c in V3_RAW]   # field-relative
               + PLANT_STATS + NDVI_STATS)                       # soil-robust raw stats


def add_relative(df: pd.DataFrame, cols=V3_RAW) -> pd.DataFrame:
    """Add <col>_rel = col - median of col over the crops of the same field.
    Label-free (uses features only), and fields never cross train/val/test."""
    df = df.copy()
    for c in cols:
        df[c + "_rel"] = df[c] - df.groupby("field_id")[c].transform("median")
    return df


# ---------- metrics ----------
def auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def top_recall(y, s, frac=0.20):
    """Share of all positives that land in the top `frac` of images by score."""
    y, s = np.asarray(y), np.asarray(s)
    if y.sum() == 0:
        return float("nan")
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-s, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


# ---------- NDVI baseline ----------
def ndvi_variants(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Three label-free NDVI scores. Field median uses only that image's field."""
    m = df["ndvi_mean"].to_numpy()
    field_med = df.groupby("field_id")["ndvi_mean"].transform("median").to_numpy()
    return {"neg_ndvi": -m, "pos_ndvi": m, "field_dev": np.abs(m - field_med)}


def pick_ndvi(val: pd.DataFrame) -> tuple[str, dict[str, float]]:
    """Choose the NDVI variant with the best validation AUC (validation only)."""
    aucs = {k: auc(val["label"], s) for k, s in ndvi_variants(val).items()}
    return max(aucs, key=lambda k: aucs[k]), aucs


# ---------- model ----------
BASE = dict(max_iter=300, learning_rate=0.05, early_stopping=True,
            class_weight="balanced", random_state=0)
GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}


def fit(X, y, **kw):
    p = {**BASE, **kw}
    return HistGradientBoostingClassifier(**p).fit(X, y)


def tune(tr: pd.DataFrame, va: pd.DataFrame, features=FEATURES):
    """Small grid, scored on validation AUC only."""
    rows = []
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, vals))
        clf = fit(tr[features], tr["label"], **kw)
        rows.append({**kw, "val_auc": auc(va["label"], clf.predict_proba(va[features])[:, 1])})
    res = pd.DataFrame(rows).sort_values("val_auc", ascending=False).reset_index(drop=True)
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in res.iloc[0][list(GRID)].items()}
    best["max_leaf_nodes"] = int(best["max_leaf_nodes"])
    return best, res


def seed_spread(tr, va, params, features=FEATURES, seeds=range(5)):
    """Validation AUC for 5 seeds. Each seed changes the model seed and draws a
    different 90% subsample of training fields, so the spread is not trivially zero."""
    out = []
    fields = tr["field_id"].unique()
    for s in seeds:
        rng = np.random.default_rng(s)
        keep = set(rng.choice(fields, size=max(1, int(0.9 * len(fields))), replace=False))
        sub = tr[tr["field_id"].isin(keep)]
        clf = fit(sub[features], sub["label"], **{**params, "random_state": s})
        out.append(auc(va["label"], clf.predict_proba(va[features])[:, 1]))
    return out


def field_bootstrap_diff(df, s_model, s_ndvi, n=1000, seed=0):
    """90% interval of (model AUC - NDVI AUC), resampling whole fields."""
    rng = np.random.default_rng(seed)
    fields = df["field_id"].to_numpy()
    uniq = np.unique(fields)
    idx_by_field = {f: np.flatnonzero(fields == f) for f in uniq}
    y = df["label"].to_numpy()
    diffs = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([idx_by_field[f] for f in pick])
        if 0 < y[ix].sum() < len(ix):
            diffs.append(auc(y[ix], s_model[ix]) - auc(y[ix], s_ndvi[ix]))
    return float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))


def top_precision(y, s, frac=0.20):
    """Share of the top `frac` of images by score that are truly positive."""
    y, s = np.asarray(y), np.asarray(s)
    k = max(1, int(round(frac * len(y))))
    return float(y[np.argsort(-s, kind="stable")[:k]].mean())


def to_unit(s: np.ndarray) -> np.ndarray:
    """Rank-scale scores to 0-1 (higher = check first). Keeps order, fixes the range."""
    s = np.asarray(s, dtype=float)
    if len(s) < 2:
        return np.zeros_like(s)
    r = pd.Series(s).rank(method="average").to_numpy()
    return (r - r.min()) / (r.max() - r.min() or 1.0)
