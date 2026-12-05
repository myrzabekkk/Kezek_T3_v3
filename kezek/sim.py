"""Mission simulator: a grid of cells, simulated drones, one mission loop.

What the sim is
  * An n x n grid (default 12 x 12). Each cell is one held-out aerial image with a true
    label (stressed or not) and a score (NDVI or model). The sim never reads images.
  * Drones start at (0, 0). Each tick a drone moves one cell (up/down/left/right) or
    spends one tick verifying. Verifying a cell takes exactly cfg['verify_ticks'] ticks.
  * Time is reported as a share of a full row sweep (T_sweep), never in minutes.

What the sim is NOT (say this when asked)
  * No flight physics, wind, batteries, radio range or packet loss between drones.
    Drones hear each other perfectly. A pilot authorizes every real flight.

Proof of fix (v3, run_mission_full(..., proof=True); off by default, so E1 and E3 do not change)
  * When a drone confirms a stressed plot, the farmer is alerted. fix_delay_ticks later the
    farmer treats it (event 'fix_applied'). proof_wait_ticks after that the plot is due for a
    second flight. A drone flies it again and re-checks it for verify_ticks:
      treatment worked -> 'fix_proven', the plot's score drops to score_after_fix
      it did not       -> 'fix_failed', the farmer is alerted again and treats it again
      still stressed after max_fix_rounds treatments -> 'escalated' (a sprayer job)
  * Whether a treatment works is a deterministic stand-in (planners.fix_works, share
    fix_success_share). Days are compressed into ticks: the real wait is about a week.
  * Proof flights compete with new cells by proof_priority / (1 + distance).

Contract with T3 (see T1_PLAYBOOK.md):
  run_mission(...) -> (curve, trace, verified)
    curve    : list of (tick, stressed_found), tick 0..t_end, so curve[t] == (t, found)
    trace    : list per tick (0..t_end) of [(drone_id, (row, col), alive), ...]
    verified : set of (row, col)
  run_mission_full(...) -> MissionResult with the same three plus event log, verify log,
  link status and targets per tick.

Drone ids are 1-based (Drone 1, 2, 3) so "Kill drone 2" in the app means id 2.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .planners import Cell, choose_task, fix_works, sweep_queues

PROOF_KINDS = ("fix_applied", "fix_proven", "fix_failed", "escalated")


def cell_name(cell: Cell) -> str:
    """Rows A-L, columns 1-12, e.g. C8 (same names as the app)."""
    return f"{chr(ord('A') + cell[0])}{cell[1] + 1}"


@dataclass
class Drone:
    id: int
    pos: Cell
    target: Cell | None = None
    progress: int = 0                 # ticks spent verifying the current target
    alive: bool = True
    queue: list = field(default_factory=list)   # sweep order only
    lost_tick: int | None = None
    released: bool = False
    kind: str = "check"               # current target: 'check' (first look) or 'proof' (after a fix)


@dataclass
class ProofRecord:
    """One stressed plot's way through flag -> treat -> prove (v3)."""
    cell: Cell
    flag_tick: int                                     # drone confirmed stress, farmer alerted
    fix_ticks: list = field(default_factory=list)      # each treatment
    check_ticks: list = field(default_factory=list)    # each proof flight's finished re-check
    proven_tick: int | None = None
    escalated_tick: int | None = None

    @property
    def resolved(self) -> bool:
        return self.proven_tick is not None or self.escalated_tick is not None

    def state_at(self, t: int) -> str | None:
        """'flagged', 'fixed' (treated, waiting for proof), 'proven', 'escalated', or None."""
        if t < self.flag_tick:
            return None
        if self.proven_tick is not None and t >= self.proven_tick:
            return "proven"
        if self.escalated_tick is not None and t >= self.escalated_tick:
            return "escalated"
        fixes = [f for f in self.fix_ticks if f <= t]
        if not fixes:
            return "flagged"
        if any(fixes[-1] < c <= t for c in self.check_ticks):
            return "flagged"    # the last treatment failed its proof; a new one is on its way
        return "fixed"


def step_towards(pos: Cell, goal: Cell) -> Cell:
    """One cell towards goal: rows first, then columns."""
    r, c = pos
    if r != goal[0]:
        r += 1 if goal[0] > r else -1
    elif c != goal[1]:
        c += 1 if goal[1] > c else -1
    return (r, c)


@dataclass
class MissionResult:
    curve: list            # [(tick, stressed_found)], tick 0..t_end
    trace: list            # per tick: [(drone_id, (r, c), alive)]
    verified: set
    verify_log: list       # [(tick, cell, drone_id, is_stressed)]
    event_log: list        # [{'tick', 'kind', 'drone', 'cells', 'text'}]
    link_up: list          # per tick: bool
    targets: list          # per tick: {drone_id: target cell or None}
    t_end: int             # last simulated tick
    complete: bool         # every cell verified?
    total_stressed: int
    n: int
    order: str
    mode: str
    events: dict
    proof: bool = False
    proofs: dict = field(default_factory=dict)    # {cell: ProofRecord}, proof mode only
    scores: dict = field(default_factory=dict)
    score_after_fix: float = 0.1

    def verified_until(self, t: int) -> set:
        """Cells verified at or before tick t (for drawing frame t)."""
        return {cell for tick, cell, _, _ in self.verify_log if tick <= t}

    def found_at(self, t: float) -> int:
        """Stressed cells verified at or before tick t (t may be fractional)."""
        if t < 0:
            return 0
        i = min(int(t), len(self.curve) - 1)
        return self.curve[i][1]

    def events_until(self, t: int) -> list:
        return [e for e in self.event_log if e["tick"] <= t]

    def as_tuple(self):
        return self.curve, self.trace, self.verified

    # --- v3: proof of fix -------------------------------------------------------
    def proof_states(self, t: int) -> dict:
        """{cell: 'flagged' | 'fixed' | 'proven' | 'escalated'} at tick t (proof mode)."""
        out = {}
        for cell, rec in self.proofs.items():
            st = rec.state_at(t)
            if st is not None:
                out[cell] = st
        return out

    def proven_at(self, t: float) -> int:
        """Plots whose fix was proven at or before tick t."""
        return sum(1 for r in self.proofs.values() if r.proven_tick is not None and r.proven_tick <= t)

    def treated_at(self, t: float) -> int:
        """Plots treated at least once at or before tick t."""
        return sum(1 for r in self.proofs.values() if r.fix_ticks and r.fix_ticks[0] <= t)

    def time_to_prove(self) -> list:
        """Ticks from the alert to the proof, for every proven plot."""
        return sorted(r.proven_tick - r.flag_tick for r in self.proofs.values() if r.proven_tick is not None)

    @property
    def proof_complete(self) -> bool:
        """Every flagged plot ends proven or escalated (True when proof mode is off)."""
        return all(r.resolved for r in self.proofs.values())

    def risk_at(self, t: int) -> dict:
        """Scores as the buyer's dashboard sees them at tick t: a proven plot drops to score_after_fix."""
        out = dict(self.scores)
        for cell, rec in self.proofs.items():
            if rec.proven_tick is not None and rec.proven_tick <= t:
                out[cell] = min(out.get(cell, 1.0), self.score_after_fix)
        return out

    def proof_summary(self, t_sweep: int | None = None) -> dict:
        """Counts and median time to prove (ticks, and share of T_sweep when given)."""
        ttp = self.time_to_prove()
        med = statistics.median(ttp) if ttp else None
        return {
            "flagged": len(self.proofs),
            "treated": sum(1 for r in self.proofs.values() if r.fix_ticks),
            "proven": len(ttp),
            "escalated": sum(1 for r in self.proofs.values() if r.escalated_tick is not None),
            "unresolved": sum(1 for r in self.proofs.values() if not r.resolved),
            "median_ticks_to_prove": med,
            "median_share_to_prove": (med / t_sweep) if (med is not None and t_sweep) else None,
        }


def _check_inputs(scores: dict, stressed: dict) -> int:
    if set(scores) != set(stressed):
        raise ValueError("scores and stressed must cover the same cells")
    n = 1 + max(r for r, _ in scores)
    if len(scores) != n * n:
        raise ValueError(f"expected a full {n}x{n} grid, got {len(scores)} cells")
    return n


def _drone_losses(events: dict) -> dict:
    """{tick: [drone ids]} from events. Accepts the single-loss keys or a list."""
    out: dict = {}
    if "drone_loss_tick" in events:
        out.setdefault(int(events["drone_loss_tick"]), []).append(int(events.get("drone_loss_id", 2)))
    for tick, did in events.get("drone_losses", []):
        out.setdefault(int(tick), []).append(int(did))
    return out


def run_mission_full(scores: dict, stressed: dict, cfg: dict, order: str = "priority",
                     mode: str = "hybrid", events: dict | None = None,
                     proof: bool = False, fix_seed: int = 0) -> MissionResult:
    """Simulate one mission.

    scores   : {(r, c): float}, higher = check first (ignored by order='sweep')
    stressed : {(r, c): bool}
    order    : 'sweep' or 'priority'
    mode     : 'hybrid' (drones keep sharing claims when the link drops) or 'central'
               (drones finish their current cell, then hold, when the link drops)
    events   : {'link_loss_tick': int, 'drone_loss_tick': int, 'drone_loss_id': int}
               or {'drone_losses': [(tick, id), ...]}
    proof    : v3 proof-of-fix pass (see the module docstring). The mission then runs until
               every flagged plot is proven or escalated, not just until every cell is checked.
    fix_seed : mixes into planners.fix_works so different fields get different treatment
               outcomes (run_pair passes the field's seed). Same seed, same outcomes.
    """
    events = dict(events or {})
    n = _check_inputs(scores, stressed)
    n_drones = int(cfg["n_drones"])
    verify_ticks = int(cfg["verify_ticks"])
    heartbeat = int(cfg["heartbeat_timeout"])
    max_ticks = int(cfg.get("max_ticks") or
                    cfg.get("max_ticks_factor", 6) * (n * n * (verify_ticks + 1) // n_drones + 2 * n))
    link_loss_tick = events.get("link_loss_tick")
    losses = _drone_losses(events)

    # v3 proof of fix
    fix_delay = max(1, int(cfg.get("fix_delay_ticks", 10)))
    proof_wait = max(1, int(cfg.get("proof_wait_ticks", 20)))
    fix_share = float(cfg.get("fix_success_share", 0.8))
    max_rounds = max(1, int(cfg.get("max_fix_rounds", 2)))
    proof_weight = float(cfg.get("proof_priority", 1.0))
    if proof:
        max_ticks += max_rounds * (fix_delay + proof_wait + 2 * n + verify_ticks)
    records: dict = {}          # {cell: ProofRecord}
    fix_due: dict = {}          # {tick: [cells the farmer treats at that tick]}
    proof_due: dict = {}        # {tick: [cells that become due for a proof flight]}
    proof_open: list = []       # due for a proof flight, not yet taken by a drone

    drones = [Drone(i + 1, (0, 0)) for i in range(n_drones)]
    by_id = {d.id: d for d in drones}
    if order == "sweep":
        for d, q in zip(drones, sweep_queues(n, n_drones)):
            d.queue = list(q)

    total = len(scores)
    total_stressed = int(sum(bool(v) for v in stressed.values()))
    verified: set = set()
    claimed: set = set()
    orphans: list = []
    found = 0
    tick = 0
    curve = [(0, 0)]
    trace = [[(d.id, d.pos, d.alive) for d in drones]]
    link_log = [True]
    target_log = [{d.id: None for d in drones}]
    verify_log: list = []
    event_log: list = []

    def log(kind, text, drone=None, cells=0, cell=None):
        e = {"tick": tick, "kind": kind, "drone": drone, "cells": cells, "text": text}
        if cell is not None:
            e["cell"] = cell
        event_log.append(e)

    def unresolved() -> bool:
        return proof and any(not r.resolved for r in records.values())

    def proof_check_done(d: Drone, cell: Cell):
        """A drone finished re-checking a treated plot."""
        rec = records[cell]
        rec.check_ticks.append(tick)
        rnd = len(rec.fix_ticks)
        name = cell_name(cell)
        if fix_works(f"{fix_seed}|{name}", rnd, fix_share):
            rec.proven_tick = tick
            log("fix_proven", f"Drone {d.id} proved the fix on {name}", drone=d.id, cell=cell)
        elif rnd < max_rounds:
            fix_due.setdefault(tick + fix_delay, []).append(cell)
            log("fix_failed", f"Drone {d.id}: {name} still stressed after treatment {rnd}; "
                              "farmer alerted again", drone=d.id, cell=cell)
        else:
            rec.escalated_tick = tick
            log("escalated", f"{name} still stressed after {rnd} treatments: sent to a sprayer",
                drone=d.id, cell=cell)

    while (len(verified) < total or unresolved()) and tick < max_ticks:
        tick += 1
        link_up = link_loss_tick is None or tick < link_loss_tick
        if link_loss_tick is not None and tick == link_loss_tick:
            log("link_loss", "Ground link lost" + (": central-only drones hold after their current cell"
                                                  if mode == "central" else ": drones keep sharing claims"))

        # Drone loss: the drone stops at once; nobody knows until the heartbeat times out.
        for did in losses.get(tick, []):
            d = by_id.get(did)
            if d is not None and d.alive:
                d.alive = False
                d.lost_tick = tick
                log("drone_silent", f"Drone {did} stopped responding", drone=did)

        # Heartbeat timeout: release the lost drone's claimed cell and remaining queue.
        for d in drones:
            if not d.alive and not d.released and d.lost_tick is not None \
                    and tick >= d.lost_tick + heartbeat:
                d.released = True
                freed = []
                proof_back = None
                if d.target is not None and d.kind == "proof":
                    proof_back = d.target          # its proof flight goes back to the open list
                    proof_open.append(d.target)
                elif d.target is not None and d.target not in verified:
                    claimed.discard(d.target)
                    freed.append(d.target)
                freed += [c for c in d.queue if c not in verified and c not in claimed]
                d.queue = []
                d.target = None
                d.kind = "check"
                if order == "sweep":
                    orphans.extend(freed)
                word = "cell" if len(freed) == 1 else "cells"
                if order == "sweep":
                    text = f"Drone {d.id} lost, {len(freed)} {word} of its route re-assigned"
                else:  # priority: no fixed route; every open cell is already shared work
                    text = (f"Drone {d.id} lost; the other drones share all remaining cells"
                            + (" (its claimed cell released)" if freed else ""))
                if proof_back is not None:
                    text += f"; its proof flight to {cell_name(proof_back)} handed back"
                log("drone_lost", text, drone=d.id, cells=len(freed))

        # Proof of fix: farmers treat plots, treated plots become due for a proof flight.
        if proof:
            for cell in fix_due.pop(tick, []):
                rec = records[cell]
                rec.fix_ticks.append(tick)
                proof_due.setdefault(tick + proof_wait, []).append(cell)
                rnd = len(rec.fix_ticks)
                log("fix_applied", f"Farmer treated {cell_name(cell)}"
                                   + (f" (treatment {rnd})" if rnd > 1 else ""), cell=cell)
            proof_open.extend(proof_due.pop(tick, []))

        # Move or verify, in drone-id order (lower id wins ties for the same cell).
        n_holding = 0
        for d in drones:
            if not d.alive:
                continue
            if d.target is None:
                d.target, d.kind = choose_task(d, order, mode, link_up, scores, verified, claimed,
                                               orphans, proof_open, proof_weight)
                d.progress = 0
                if d.target is None:
                    n_holding += 1
                    continue  # holding: asked for work, got none
                if d.kind == "proof":
                    proof_open.remove(d.target)
                else:
                    claimed.add(d.target)
            if d.pos != d.target:
                d.pos = step_towards(d.pos, d.target)
            else:
                d.progress += 1
                if d.progress >= verify_ticks:
                    cell = d.target
                    if d.kind == "proof":
                        proof_check_done(d, cell)
                    else:
                        verified.add(cell)
                        claimed.discard(cell)
                        is_stressed = bool(stressed[cell])
                        found += is_stressed
                        verify_log.append((tick, cell, d.id, is_stressed))
                        if proof and is_stressed:
                            records[cell] = ProofRecord(cell, flag_tick=tick)
                            fix_due.setdefault(tick + fix_delay, []).append(cell)
                    d.target = None
                    d.kind = "check"
                    d.progress = 0

        curve.append((tick, found))
        trace.append([(d.id, d.pos, d.alive) for d in drones])
        link_log.append(link_up)
        target_log.append({d.id: d.target for d in drones})

        # Stop early when nothing can change any more: every live drone asked for work
        # and got none, and no lost drone is still waiting for its heartbeat timeout.
        all_holding = n_holding == sum(d.alive for d in drones)
        pending_release = any(not d.alive and not d.released for d in drones)
        future_loss = any(t > tick for t in losses)
        future_proof = bool(fix_due or proof_due)    # farmers still treating, proofs not yet due
        work_left = len(verified) < total or unresolved()
        if all_holding and not pending_release and not future_loss and not future_proof and work_left:
            log("stalled", _left_text("Mission stopped", total - len(verified), records))
            break

    complete = len(verified) == total
    if (not complete or unresolved()) and (not event_log or event_log[-1]["kind"] != "stalled"):
        log("stalled", _left_text("Mission hit the tick cap", total - len(verified), records))

    return MissionResult(curve=curve, trace=trace, verified=verified, verify_log=verify_log,
                         event_log=event_log, link_up=link_log, targets=target_log, t_end=tick,
                         complete=complete, total_stressed=total_stressed, n=n, order=order,
                         mode=mode, events=events, proof=proof, proofs=records, scores=dict(scores),
                         score_after_fix=float(cfg.get("score_after_fix", 0.1)))


def _left_text(prefix: str, cells_left: int, records: dict) -> str:
    unproven = sum(1 for r in records.values() if not r.resolved)
    parts = []
    if cells_left:
        parts.append(f"{cells_left} cells left unverified")
    if unproven:
        parts.append(f"{unproven} fixes left unproven")
    return f"{prefix}: " + (", ".join(parts) if parts else "nothing left")


def run_mission(scores: dict, stressed: dict, cfg: dict, order: str = "priority",
                mode: str = "hybrid", events: dict | None = None, proof: bool = False,
                fix_seed: int = 0):
    """Data-contract version: returns (curve, trace, verified)."""
    return run_mission_full(scores, stressed, cfg, order, mode, events, proof, fix_seed).as_tuple()


def sweep_time(stressed: dict, cfg: dict) -> int:
    """T_sweep: ticks for a no-event row sweep to verify every cell of this grid.

    It does not depend on scores, only on grid size, drones and verify_ticks.
    """
    zeros = {c: 0.0 for c in stressed}
    res = run_mission_full(zeros, stressed, cfg, order="sweep", mode="hybrid", events=None)
    if not res.complete:
        raise RuntimeError("row sweep did not finish: raise max_ticks_factor")
    return res.t_end
