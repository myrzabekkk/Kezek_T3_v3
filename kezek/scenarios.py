"""Scenarios for the demo (T3) and for E3.

T3's Mission tab calls run_pair(field, scenario, cfg) once per Run press. It takes a few
milliseconds; the app then replays result.trace frame by frame.

Demo panels (Plan v2, section 6; proof added in v3):
  normal     : left = row sweep            right = Kezek (model scores, hybrid)
  drone_lost : left = row sweep, drone lost right = Kezek, same drone lost
  link_lost  : left = Kezek central-only   right = Kezek hybrid   (link drops at 40%)
  proof      : left = Kezek, check only    right = Kezek, check, fix and prove (v3)
"""
from __future__ import annotations

from .fields import Field
from .sim import MissionResult, run_mission_full, sweep_time

DEMO_SCENARIOS = {
    "normal": "Normal",
    "drone_lost": "Drone lost",
    "link_lost": "Ground link lost",
    "proof": "Fix and prove",
}

# E3: same fields, model scores. (label, order, mode, which event)
E3_SCENARIOS = [
    ("No event", "priority", "hybrid", None),
    ("Link loss, central-only", "priority", "central", "link"),
    ("Link loss, hybrid", "priority", "hybrid", "link"),
    ("Drone loss, hybrid", "priority", "hybrid", "drone"),
]


def event_tick(t_sweep: int, cfg: dict) -> int:
    """Tick at which events happen: event_at_share (40%) of T_sweep, at least tick 1."""
    return max(1, round(cfg["event_at_share"] * t_sweep))


def make_events(kind: str | None, t_sweep: int, cfg: dict, tick: int | None = None,
                drone_id: int | None = None) -> dict:
    """kind: None, 'link' or 'drone'. tick/drone_id override the config (Kill button)."""
    t = tick if tick is not None else event_tick(t_sweep, cfg)
    if kind is None:
        return {}
    if kind == "link":
        return {"link_loss_tick": int(t)}
    if kind == "drone":
        return {"drone_loss_tick": int(t), "drone_loss_id": int(drone_id or cfg["drone_loss_id"])}
    raise ValueError(f"unknown event kind {kind!r}")


def run_pair(field: Field, scenario: str, cfg: dict, scorer: str | None = None,
             tick: int | None = None, drone_id: int | None = None) -> dict:
    """Both demo panels for one scenario on one field.

    Returns {'t_sweep', 'event_tick', 'scenario',
             'left':  {'title', 'result': MissionResult},
             'right': {'title', 'result': MissionResult}}
    """
    t_sweep = sweep_time(field.stressed, cfg)
    name = scorer or cfg.get("kezek_scorer", "model")
    scores = field.scores[name if name in field.scores else "model"]   # no v3 column yet: v2 scores
    if scenario == "normal":
        ev = {}
        left = ("Row sweep", run_mission_full(scores, field.stressed, cfg, "sweep", "hybrid", ev))
        right = ("Kezek", run_mission_full(scores, field.stressed, cfg, "priority", "hybrid", ev))
    elif scenario == "drone_lost":
        ev = make_events("drone", t_sweep, cfg, tick, drone_id)
        left = ("Row sweep", run_mission_full(scores, field.stressed, cfg, "sweep", "hybrid", ev))
        right = ("Kezek", run_mission_full(scores, field.stressed, cfg, "priority", "hybrid", ev))
    elif scenario == "link_lost":
        ev = make_events("link", t_sweep, cfg, tick)
        left = ("Central-only", run_mission_full(scores, field.stressed, cfg, "priority", "central", ev))
        right = ("Hybrid", run_mission_full(scores, field.stressed, cfg, "priority", "hybrid", ev))
    elif scenario == "proof":
        ev = make_events("drone", t_sweep, cfg, tick, drone_id) if tick is not None else {}
        left = ("Check only", run_mission_full(scores, field.stressed, cfg, "priority", "hybrid", ev))
        right = ("Check, fix, prove", run_mission_full(scores, field.stressed, cfg, "priority", "hybrid",
                                                       ev, proof=True, fix_seed=field.seed))
    else:
        raise ValueError(f"unknown scenario {scenario!r}; use one of {list(DEMO_SCENARIOS)}")
    return {
        "scenario": scenario,
        "t_sweep": t_sweep,
        "event_tick": ev.get("link_loss_tick", ev.get("drone_loss_tick")),
        "left": {"title": left[0], "result": left[1]},
        "right": {"title": right[0], "result": right[1]},
    }


def mission_pct(tick: int, t_sweep: int) -> float:
    """Mission time shown on screen: percent of a full row sweep."""
    return 100.0 * tick / t_sweep


def counter_text(res: MissionResult, tick: int, t_sweep: int) -> str:
    """'Stressed found 9/31 · mission 25%' for the frame at `tick` (plus fixes proven in proof mode)."""
    text = (f"Stressed found {res.found_at(tick)}/{res.total_stressed} · "
            f"mission {mission_pct(tick, t_sweep):.0f}%")
    if res.proof:
        text += f" · fixes proven {res.proven_at(tick)}"
    return text
