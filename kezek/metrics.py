"""Discovery-curve metrics. Time is always a share of T_sweep."""
from __future__ import annotations

import math

import numpy as np


def found_by(curve, t_cut: float) -> int:
    """Stressed cells found at or before tick t_cut. curve is [(tick, found)], found non-decreasing."""
    return max((f for t, f in curve if t <= t_cut), default=0)


def d25(curve, t_sweep: int, total_stressed: int, cutoff: float = 0.25) -> float:
    """Share of stressed cells verified by `cutoff` x T_sweep. NaN if the field has none."""
    if total_stressed == 0:
        return math.nan
    return found_by(curve, cutoff * t_sweep) / total_stressed


def share_by(curve, t_sweep: int, total_stressed: int, share: float = 1.0) -> float:
    """Same as d25 at any cut-off. E3 uses share=1.0 (stressed verified by T_sweep)."""
    return d25(curve, t_sweep, total_stressed, cutoff=share)


def curve_grid(curve_max: float = 1.5, step: float = 0.05) -> np.ndarray:
    """0%, 5%, ... 150% of T_sweep."""
    k = int(round(curve_max / step))
    return np.round(np.arange(k + 1) * step, 6)


def resample_curve(curve, t_sweep: int, total_stressed: int,
                   curve_max: float = 1.5, step: float = 0.05) -> np.ndarray:
    """Discovery curve as share of stressed found at each point of curve_grid().

    Lets curves from fields with different T_sweep be averaged. After the mission
    ends, the last value carries forward.
    """
    xs = curve_grid(curve_max, step)
    if total_stressed == 0:
        return np.full(len(xs), np.nan)
    ticks = np.array([t for t, _ in curve], dtype=float)
    found = np.array([f for _, f in curve], dtype=float)
    idx = np.searchsorted(ticks, xs * t_sweep, side="right") - 1
    vals = np.where(idx >= 0, found[np.clip(idx, 0, None)], 0.0)
    return vals / total_stressed
