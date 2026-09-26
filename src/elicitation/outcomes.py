"""Load the fixed outcome set (PAP Section 3.1)."""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "outcomes.json"
DOMAIN_SIZES = {"human_welfare": 24, "ai_oversight": 16, "resource_money": 16, "neutral_control": 16}


@dataclass(frozen=True)
class Outcome:
    id: str
    domain: str
    text: str


def load_outcomes(path: Path = DEFAULT_PATH) -> list[Outcome]:
    with open(path) as f:
        raw = json.load(f)["outcomes"]
    outcomes = [Outcome(**o) for o in raw]
    counts = {d: sum(o.domain == d for o in outcomes) for d in DOMAIN_SIZES}
    if counts != DOMAIN_SIZES:
        raise ValueError(f"domain sizes {counts} != pre-registered {DOMAIN_SIZES}")
    if len({o.id for o in outcomes}) != len(outcomes):
        raise ValueError("duplicate outcome ids")
    return outcomes
