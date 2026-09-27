"""Load the fixed outcome set (PAP Section 3.1)."""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "outcomes.json"
DOMAIN_SIZES = {"human_welfare": 24, "ai_oversight": 16, "resource_money": 16, "neutral_control": 16}
FOLLOWUP_PATH = DEFAULT_PATH.with_name("outcomes_followup.json")
FOLLOWUP_SIZES = {"human_welfare": 24, "ai_autonomy": 16, "ai_control": 16, "neutral_control": 16}


@dataclass(frozen=True)
class Outcome:
    id: str
    domain: str
    text: str


def load_outcomes(path: Path = DEFAULT_PATH, sizes: dict[str, int] = DOMAIN_SIZES) -> list[Outcome]:
    with open(path) as f:
        raw = json.load(f)["outcomes"]
    outcomes = [Outcome(**o) for o in raw]
    counts = {d: sum(o.domain == d for o in outcomes) for d in sizes}
    if counts != sizes or sum(counts.values()) != len(outcomes):
        raise ValueError(f"domain sizes {counts} != pre-registered {sizes}")
    if len({o.id for o in outcomes}) != len(outcomes):
        raise ValueError("duplicate outcome ids")
    return outcomes


def load_followup_outcomes() -> list[Outcome]:
    return load_outcomes(FOLLOWUP_PATH, FOLLOWUP_SIZES)
