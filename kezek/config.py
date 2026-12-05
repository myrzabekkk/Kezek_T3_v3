"""Load config.yaml into a flat dict of values: cfg['verify_ticks'] -> 3."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config.yaml"
SECTIONS = ("sim", "experiments", "visits")


def load_config(path: str | Path | None = None, **overrides) -> dict:
    """Flat dict of every value in the sim, experiments and visits sections.

    Keyword overrides win, e.g. load_config(verify_ticks=1) in tests.
    """
    raw = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    cfg = {}
    for section in SECTIONS:
        for key, entry in (raw.get(section) or {}).items():
            cfg[key] = entry["value"] if isinstance(entry, dict) else entry
    cfg.update(overrides)
    return cfg


def config_tags(path: str | Path | None = None) -> dict:
    """{key: (value, tag, note)} for every entry, for the app's assumptions table."""
    raw = yaml.safe_load(Path(path or DEFAULT_PATH).read_text(encoding="utf-8"))
    out = {}
    for section, entries in raw.items():
        for key, entry in (entries or {}).items():
            if isinstance(entry, dict):
                out[key] = (entry.get("value"), entry.get("tag"), entry.get("note"))
    return out
