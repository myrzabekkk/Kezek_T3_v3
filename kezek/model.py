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
