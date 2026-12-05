"""v3: the agronomist's days across the buyer's farms (screen -> check -> fix -> prove).

The simulator (sim.py) is one field seen by drones. This module is one step up: a portfolio
of farms seen by the sugar factory's agronomists, who drive to flagged farms and fly a
Kezek drone there.

  demo_farms(df, cfg)   the held-out fields of scores.csv as a demo portfolio of farms
  run_visits(...)       day by day: plan_visits() picks today's farms, each visit has an outcome
  portfolio_counts(...) how many farms are in each state, for the buyer dashboard

Rules (all numbers in config.yaml, section visits, tagged assumption):
  * Only farms the satellite screen flags are visited. If scores.csv has T2's satellite_flag
    column, a farm is flagged when any of its plots is; otherwise the farm_flag_share riskiest
    farms are flagged (a stand-in for the screen, labelled as such).
  * A check visit on a truly stressed farm alerts the farmer; the farm waits for its proof
    flight proof_wait_days later. On a healthy farm the visit clears it.
  * A proof visit proves the fix (planners.fix_works, share fix_success_share), or the farmer
    is alerted again; after max_fix_rounds treatments the farm is escalated to a sprayer.

What it is NOT: real farm positions, real distances or real treatment outcomes. Positions in
the demo portfolio are made up (demo_radius_km), and the farms are US fields from
Agriculture-Vision, not Kyrgyz beet farms. Say so on any screen that shows them.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fields import SCORERS
from .planners import FARM_STATES, Farm, Visit, batch_sprayer_trips, fix_works, plan_visits


@dataclass
class VisitDay:
    day: int
    visits: list                                  # [Visit]
    outcomes: dict = field(default_factory=dict)  # {farm_id: 'alerted' | 'cleared' | 'proven' | 'alert_again' | 'escalated'}


@dataclass
class Season:
    days: list            # [VisitDay]
    farms: list           # [Farm] at the end
    truth: dict           # {farm_id: truly stressed}
    sprayer_trips: list   # [[farm_id, ...]]
    start: dict           # {farm_id: status} before day 1

    def state_on(self, day: int) -> dict:
        """{farm_id: status} at the end of `day` (day 0 = before the first visit)."""
        states = dict(self.start)
        for d in self.days:
            if d.day > day:
                break
            for fid, out in d.outcomes.items():
                states[fid] = OUTCOME_STATE[out]
        return states


OUTCOME_STATE = {"alerted": "waiting_proof", "cleared": "clear", "proven": "proven",
                 "alert_again": "waiting_proof", "escalated": "escalated"}


def demo_farms(df: pd.DataFrame, cfg: dict, split: str = "test", scorer: str = "model",
               seed: int = 0) -> tuple[list[Farm], dict]:
    """The `split` fields of scores.csv as farms. Returns (farms, truth).

    risk  : mean score of the farm's plots (scorer 'model', or 'model_v3' when present)
    truth : True if at least farm_stress_share of its plots are labelled stressed
    flag  : any plot with satellite_flag == 1 if T2's column exists, else the riskiest
            farm_flag_share of farms (stand-in for the satellite screen)
    x, y  : made-up positions within demo_radius_km of the base (default_rng(seed))
    """
    col = SCORERS.get(scorer, "score_model")
    if col not in df.columns:
        col = "score_model"
    rows = df[df["split"] == split]
    g = rows.groupby("field_id", sort=True)
    risk = g[col].mean()
    truth = (g["label"].mean() >= float(cfg.get("farm_stress_share", 0.5))).to_dict()
    if "satellite_flag" in rows.columns:
        flagged = set(g["satellite_flag"].max().loc[lambda s: s.astype(float) > 0].index)
    else:
        k = max(1, round(float(cfg.get("farm_flag_share", 0.15)) * len(risk)))
        flagged = set(risk.sort_values(ascending=False, kind="stable").index[:k])
    rng = np.random.default_rng(seed)
    radius = float(cfg.get("demo_radius_km", 40))
    farms = []
    for fid in risk.index:          # sorted by field id, so positions do not depend on scores
        r = radius * np.sqrt(rng.random())
        a = 2 * np.pi * rng.random()
        farms.append(Farm(id=str(fid), risk=float(risk[fid]), x_km=round(float(r * np.cos(a)), 2),
                          y_km=round(float(r * np.sin(a)), 2),
                          status="flagged" if fid in flagged else "unscreened"))
    return farms, {str(k): bool(v) for k, v in truth.items()}


def visit_outcome(farm: Farm, visit: Visit, truly_stressed: bool, cfg: dict) -> str:
    """What one visit finds. Changes `farm` in place and returns the outcome word."""
    if visit.kind == "check":
        if not truly_stressed:
            farm.status = "clear"
            return "cleared"
        farm.status, farm.rounds, farm.proof_due_day = "waiting_proof", 1, None
        return "alerted"
    # proof flight
    if fix_works(f"farm|{farm.id}", farm.rounds, float(cfg.get("fix_success_share", 0.8))):
        farm.status, farm.proof_due_day = "proven", None
        return "proven"
    if farm.rounds < int(cfg.get("max_fix_rounds", 2)):
        farm.rounds += 1
        farm.status = "waiting_proof"
        return "alert_again"
    farm.status, farm.proof_due_day = "escalated", None
    return "escalated"


def run_visits(farms: list[Farm], truth: dict, cfg: dict, days: int = 30,
               agronomists: int = 1) -> Season:
    """Run `days` days. Each day every agronomist takes farms_per_day farms from one shared list.

    The input farms are not changed. Visits of day d have their proof due on d + proof_wait_days.
    """
    farms = deepcopy(farms)
    by_id = {f.id: f for f in farms}
    start = {f.id: f.status for f in farms}
    per_day = int(cfg.get("farms_per_day", 8)) * max(1, int(agronomists))
    km = float(cfg.get("km_per_unit", 10))
    wait = int(cfg.get("proof_wait_days", 7))
    log = []
    for day in range(1, days + 1):
        visits = plan_visits(farms, day, per_day, km)
        out = {}
        for v in visits:
            f = by_id[v.farm_id]
            word = visit_outcome(f, v, bool(truth.get(f.id, False)), cfg)
            if f.status == "waiting_proof":
                f.proof_due_day = day + wait
            out[f.id] = word
        log.append(VisitDay(day, visits, out))
    trips = batch_sprayer_trips(farms, float(cfg.get("sprayer_batch_radius_km", 5)))
    return Season(days=log, farms=farms, truth=dict(truth), sprayer_trips=trips, start=start)


def portfolio_counts(farms: list[Farm]) -> dict:
    """{state: number of farms} for every state in FARM_STATES (zeros included)."""
    out = {s: 0 for s in FARM_STATES}
    for f in farms:
        out[f.status] = out.get(f.status, 0) + 1
    return out


def first_day_all_resolved(season: Season) -> int | None:
    """First day after which no farm is flagged or waiting for proof (None if never)."""
    for d in season.days:
        st = season.state_on(d.day)
        if not any(s in ("flagged", "waiting_proof") for s in st.values()):
            return d.day
    return None
