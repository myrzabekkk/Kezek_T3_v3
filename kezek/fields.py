"""Fields: turn T2's outputs/scores.csv into 12 x 12 grids, one per seed.

scores.csv columns (data contract): image_id, field_id, split, label, score_ndvi, score_model
Optional (v3): score_model_v3 (T2's soil-robust model), satellite_flag (T2's simulated screen).
Scores are 0-1, higher = check first. T1 only uses the 'test' rows.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["image_id", "field_id", "split", "label", "score_ndvi", "score_model"]
SCORERS = {"ndvi": "score_ndvi", "model": "score_model", "model_v3": "score_model_v3"}
OPTIONAL = ["score_model_v3", "satellite_flag"]


@dataclass
class Field:
    seed: int
    n: int
    image_ids: dict      # {(r, c): image_id}
    field_ids: dict      # {(r, c): source field_id}
    stressed: dict       # {(r, c): bool}
    scores: dict         # {'ndvi': {...}, 'model': {...}, and 'model_v3': {...} if scores.csv has it}

    @property
    def total_stressed(self) -> int:
        return int(sum(self.stressed.values()))


def load_scores(path: str | Path = "outputs/scores.csv") -> pd.DataFrame:
    """Read and check scores.csv. Missing model scores fall back to NDVI (plan, audit Q11)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. T2 writes it (Wed 17:00). Until then run with --fake.")
    df = pd.read_csv(path, dtype={"image_id": str, "field_id": str, "split": str})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}; contract is {REQUIRED}")
    return clean_scores(df)


def clean_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["label"].astype(int)
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("label must be 0 or 1")
    n_model_nan = int(df["score_model"].isna().sum())
    if n_model_nan:
        warnings.warn(f"{n_model_nan} rows have no model score: using their NDVI score")
        df["score_model"] = df["score_model"].fillna(df["score_ndvi"])
    n_ndvi_nan = int(df["score_ndvi"].isna().sum())
    if n_ndvi_nan:
        warnings.warn(f"{n_ndvi_nan} rows have no NDVI score: scored 0, so they are checked last")
        df[["score_ndvi", "score_model"]] = df[["score_ndvi", "score_model"]].fillna(0.0)
    if "score_model_v3" in df.columns:
        n_v3_nan = int(df["score_model_v3"].isna().sum())
        if n_v3_nan:
            warnings.warn(f"{n_v3_nan} rows have no v3 model score: using their v2 model score")
            df["score_model_v3"] = df["score_model_v3"].fillna(df["score_model"])
    for col in ("score_ndvi", "score_model", "score_model_v3"):
        if col not in df.columns:
            continue
        lo, hi = df[col].min(), df[col].max()
        if lo < 0 or hi > 1:
            raise ValueError(f"{col} must be scaled to 0-1 (got {lo:.3f}..{hi:.3f})")
    return df


def build_field(df: pd.DataFrame, seed: int, n: int = 12, split: str = "test") -> Field:
    """Pick n*n images from `split` rows with default_rng(seed), place them row by row."""
    rows = df[df["split"] == split].reset_index(drop=True)
    if len(rows) < n * n:
        raise ValueError(f"only {len(rows)} '{split}' rows; need {n * n} for a {n}x{n} field")
    rng = np.random.default_rng(seed)
    pick = rows.iloc[rng.choice(len(rows), size=n * n, replace=False)].reset_index(drop=True)
    cells = [(r, c) for r in range(n) for c in range(n)]
    return Field(
        seed=seed, n=n,
        image_ids={cell: pick.at[i, "image_id"] for i, cell in enumerate(cells)},
        field_ids={cell: pick.at[i, "field_id"] for i, cell in enumerate(cells)},
        stressed={cell: bool(pick.at[i, "label"]) for i, cell in enumerate(cells)},
        scores={name: {cell: float(pick.at[i, col]) for i, cell in enumerate(cells)}
                for name, col in SCORERS.items() if col in pick.columns},
    )


def has_scorer(df: pd.DataFrame, name: str) -> bool:
    """Is this scorer ('ndvi', 'model', 'model_v3') in the scores table?"""
    return SCORERS.get(name, "") in df.columns


def fake_scores(n_fields: int = 80, images_per_field: int = 60, prevalence: float = 0.25,
                seed: int = 0) -> pd.DataFrame:
    """Synthetic scores.csv so T1 and T3 are never blocked. NOT real data, never for the deck.

    The fake model separates stressed cells better than the fake NDVI, roughly AUC 0.80 vs 0.65.
    The fake v3 model has the same strength as the fake v2 model with its own noise, so
    v2 vs v3 comparisons on fake data show the format only, never a result.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_fields):
        split = "val" if f % 2 == 0 else "test"
        for i in range(images_per_field):
            label = int(rng.random() < prevalence)
            ndvi = 1 / (1 + np.exp(-(0.55 * label + rng.normal(0, 1.0) - 0.3)))
            model = 1 / (1 + np.exp(-(1.25 * label + rng.normal(0, 1.0) - 0.6)))
            rows.append((f"FAKE{f:03d}_{i:03d}", f"FAKE{f:03d}", split, label,
                         round(float(ndvi), 4), round(float(model), 4)))
    df = pd.DataFrame(rows, columns=REQUIRED)
    # Drawn after the v2 columns, so adding v3 left every v2 fake score unchanged.
    rng3 = np.random.default_rng(seed + 1)
    df["score_model_v3"] = np.round(1 / (1 + np.exp(-(1.25 * df["label"] + rng3.normal(0, 1.0, len(df)) - 0.6))), 4)
    return df


def get_scores(path: str | Path = "outputs/scores.csv", fake: bool = False) -> tuple[pd.DataFrame, bool]:
    """(dataframe, is_fake). Scripts call this so --fake works everywhere."""
    if fake:
        return fake_scores(), True
    df = load_scores(path)
    is_fake = bool(df["image_id"].astype(str).str.startswith("FAKE").any())
    return df, is_fake
