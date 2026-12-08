"""Split free-text eligibility into individual inclusion and exclusion criteria."""
import re
from dataclasses import dataclass


@dataclass
class Criterion:
    kind: str  # "inclusion" or "exclusion"
    text: str


_HEADER = re.compile(r"^\s*(inclusion|exclusion)\s+criteria\s*:?\s*$", re.I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def split_criteria(eligibility: str) -> list[Criterion]:
    criteria: list[Criterion] = []
    kind = "inclusion"
    for raw in eligibility.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _HEADER.match(line)
        if m:
            kind = m.group(1).lower()
            continue
        text = _BULLET.sub("", line).strip()
        if len(text) > 2:
            criteria.append(Criterion(kind, text))
    return criteria
