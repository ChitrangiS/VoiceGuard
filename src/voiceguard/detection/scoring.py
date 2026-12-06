"""Classification stage: turn candidates into scores. No decisions are made here.

score(candidate) = severity_weight * confidence, amplified by repetition across turns:
    s_n = 1 - (1 - s) ** min(occurrences, 3)
risk(conversation) = noisy-OR over candidates = 1 - prod(1 - s_i)

Properties (tested): bounded in [0, 1]; adding a candidate never lowers risk; monotone in
severity and confidence.
"""

import math
from collections.abc import Iterable

from voiceguard.detection.types import Candidate
from voiceguard.domain.enums import Severity

SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.LOW: 0.25,
    Severity.MEDIUM: 0.5,
    Severity.HIGH: 0.75,
    Severity.CRITICAL: 1.0,
}
_MAX_REPEAT = 3


def candidate_score(c: Candidate) -> float:
    base = SEVERITY_WEIGHT[c.severity] * min(max(c.confidence, 0.0), 1.0)
    repeats = max(1, min(c.occurrences, _MAX_REPEAT))
    return 1.0 - (1.0 - base) ** repeats


def risk_score(candidates: Iterable[Candidate]) -> float:
    remaining = math.prod(1.0 - candidate_score(c) for c in candidates)
    return min(1.0, max(0.0, 1.0 - remaining))
