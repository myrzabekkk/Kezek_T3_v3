"""Planners: which cell a drone takes next, and which farm the agronomist visits next.

Inside one field (the simulator), all deterministic (ties broken by lower row, then lower column):
  sweep    : one snake path cut into n_drones consecutive pieces, one queue per drone.
  priority : among free cells, the highest score / (1 + distance). Used for NDVI and model scores.
  link loss: 'central' drones hold once the ground link is down; 'hybrid' drones keep
             choosing by priority and share claims among themselves.
  proof    : (v3) a treated plot that is due for its second flight competes with new cells,
             valued proof_priority / (1 + distance).

Across farms (v3, the agronomist's day):
  visits   : flagged farms and farms whose proof flight is due, ranked by
             risk / (1 + distance), capped at farms_per_day. See plan_visits().
  sprayers : farms still stressed after every treatment are grouped into shared sprayer
             trips by distance. See batch_sprayer_trips().
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

Cell = tuple[int, int]


def dist(a: Cell, b: Cell) -> int:
    """Manhattan distance: drones move up, down, left or right, one cell per tick."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def snake_path(n: int) -> list[Cell]:
    """Left to right on even rows, right to left on odd rows."""
    path = []
    for r in range(n):
        cols = range(n) if r % 2 == 0 else range(n - 1, -1, -1)
        path.extend((r, c) for c in cols)
    return path


def sweep_queues(n: int, n_drones: int) -> list[list[Cell]]:
    """Cut the snake path into n_drones consecutive pieces of (almost) equal length."""
    path = snake_path(n)
    base, extra = divmod(len(path), n_drones)
    queues, start = [], 0
    for i in range(n_drones):
        size = base + (1 if i < extra else 0)
        queues.append(path[start:start + size])
        start += size
    return queues


def _free(cell: Cell, verified: set, claimed: set) -> bool:
    return cell not in verified and cell not in claimed


def choose_priority(pos: Cell, scores: dict, verified: set, claimed: set) -> Cell | None:
    """Highest score / (1 + distance) among cells not verified and not claimed."""
    best, best_key = None, None
    for cell, s in scores.items():
        if not _free(cell, verified, claimed):
            continue
        # Sort key: higher value first, then lower row, then lower column.
        key = (-(s / (1 + dist(pos, cell))), cell[0], cell[1])
        if best_key is None or key < best_key:
            best, best_key = cell, key
    return best


def choose_sweep(queue: list[Cell], orphans: list[Cell], pos: Cell,
                 verified: set, claimed: set) -> Cell | None:
    """Next cell from the drone's own queue; once empty, the nearest orphaned cell.

    Orphans are cells released by a lost drone, so a lost drone's row is never skipped.
    """
    while queue:
        cell = queue.pop(0)
        if _free(cell, verified, claimed):
            return cell
    free = [c for c in orphans if _free(c, verified, claimed)]
    if not free:
        return None
    cell = min(free, key=lambda c: (dist(pos, c), c[0], c[1]))
    orphans.remove(cell)
    return cell


def choose(drone, order: str, mode: str, link_up: bool, scores: dict,
           verified: set, claimed: set, orphans: list[Cell]) -> Cell | None:
    """The one entry point sim.py calls. Returns None when the drone should hold."""
    if not link_up and mode == "central":
        return None  # central-only: no new orders without the ground link
    if order == "sweep":
        return choose_sweep(drone.queue, orphans, drone.pos, verified, claimed)
    if order == "priority":
        return choose_priority(drone.pos, scores, verified, claimed)
    raise ValueError(f"unknown order {order!r}: use 'sweep' or 'priority'")


# ------------------------------------------------------------------ v3: proof flights


def choose_proof(pos: Cell, proof_open: list[Cell], weight: float = 1.0) -> tuple[Cell | None, float]:
    """Best plot waiting for its proof flight: weight / (1 + distance). Returns (cell, value)."""
    best, best_key = None, None
    for cell in proof_open:
        key = (-(weight / (1 + dist(pos, cell))), cell[0], cell[1])
        if best_key is None or key < best_key:
            best, best_key = cell, key
    return best, (-best_key[0] if best_key else 0.0)


def choose_task(drone, order: str, mode: str, link_up: bool, scores: dict, verified: set,
                claimed: set, orphans: list[Cell], proof_open: list[Cell],
                proof_weight: float = 1.0) -> tuple[Cell | None, str]:
    """choose() plus proof flights. Returns (cell, kind), kind 'check' or 'proof'.

    priority: the proof plot wins when proof_weight / (1 + its distance) is at least the best
              new cell's score / (1 + its distance).
    sweep   : a due proof plot is flown before the next cell of the drone's own queue.
    central : with the ground link down, no new orders of either kind.
    """
    if not proof_open:
        return choose(drone, order, mode, link_up, scores, verified, claimed, orphans), "check"
    if not link_up and mode == "central":
        return None, "check"
    proof_cell, proof_value = choose_proof(drone.pos, proof_open, proof_weight)
    if order == "sweep":
        return proof_cell, "proof"
    if order != "priority":
        raise ValueError(f"unknown order {order!r}: use 'sweep' or 'priority'")
    cell = choose_priority(drone.pos, scores, verified, claimed)
    if cell is None:
        return proof_cell, "proof"
    check_value = scores[cell] / (1 + dist(drone.pos, cell))
    if proof_value >= check_value:
        return proof_cell, "proof"
    return cell, "check"


def fix_works(key: str, round_no: int, share: float) -> bool:
    """Did treatment number `round_no` on this plot or farm work?

    A deterministic stand-in for the real outcome (an assumption, config fix_success_share):
    the same key and round always give the same answer, and over many keys about `share`
    of treatments work. Uses crc32, not hash(), so it is the same on every computer.
    """
    h = zlib.crc32(f"{key}|{round_no}".encode("utf-8")) % 10_000
    return h < share * 10_000


# ------------------------------------------------------------------ v3: agronomist visits

FARM_STATES = ("flagged", "waiting_proof", "proven", "clear", "escalated", "unscreened")


@dataclass
class Farm:
    """One contract farm in the buyer's portfolio.

    status
      unscreened    : the satellite screen did not flag it; nobody drives there
      flagged       : the satellite screen flagged it; an agronomist should fly a drone over it
      waiting_proof : the drone confirmed stress, the farmer was alerted and treats it;
                      a proof flight is due on proof_due_day
      proven        : the proof flight showed the treatment worked; off the list
      clear         : the drone found no stress; off the list
      escalated     : still stressed after max_fix_rounds treatments; needs a sprayer
    """
    id: str
    risk: float                      # 0-1, higher = more likely stressed
    x_km: float = 0.0                # position relative to the agronomist's base
    y_km: float = 0.0
    status: str = "flagged"
    proof_due_day: int | None = None
    rounds: int = 0                  # treatments so far

    @property
    def distance_km(self) -> float:
        return math.hypot(self.x_km, self.y_km)


@dataclass
class Visit:
    farm_id: str
    kind: str          # 'check' (first drone flight) or 'proof' (second flight after a treatment)
    priority: float
    distance_km: float


def visit_priority(risk: float, distance_km: float, km_per_unit: float = 10.0) -> float:
    """risk / (1 + distance), with distance counted in units of km_per_unit (10 km by default)."""
    return risk / (1 + distance_km / km_per_unit)


def plan_visits(farms: list[Farm], day: int, per_day: int, km_per_unit: float = 10.0) -> list[Visit]:
    """Today's ranked visit list for one agronomist.

    In:  flagged farms (kind 'check') and farms whose proof flight is due today or overdue
         (kind 'proof'). Out: proven, clear, escalated, unscreened farms and proofs not yet due.
    Ranked by risk / (1 + distance), then nearer first, then farm id. At most per_day farms.
    """
    visits = []
    for f in farms:
        if f.status == "flagged":
            kind = "check"
        elif f.status == "waiting_proof" and f.proof_due_day is not None and f.proof_due_day <= day:
            kind = "proof"
        else:
            continue
        visits.append(Visit(f.id, kind, visit_priority(f.risk, f.distance_km, km_per_unit), f.distance_km))
    visits.sort(key=lambda v: (-v.priority, v.distance_km, v.farm_id))
    return visits[:max(0, int(per_day))]


def batch_sprayer_trips(farms: list[Farm], radius_km: float = 5.0) -> list[list[str]]:
    """Group escalated farms into sprayer trips (outbreaks only, never single small spots).

    Greedy and deterministic: the nearest open farm to the base starts a trip, and every open
    farm within radius_km of it joins. Repeat until every escalated farm is in a trip.
    """
    todo = sorted((f for f in farms if f.status == "escalated"), key=lambda f: (f.distance_km, f.id))
    trips = []
    while todo:
        first = todo[0]
        trip = [f for f in todo if math.hypot(f.x_km - first.x_km, f.y_km - first.y_km) <= radius_km]
        ids = {f.id for f in trip}
        trips.append([f.id for f in trip])
        todo = [f for f in todo if f.id not in ids]
    return trips
