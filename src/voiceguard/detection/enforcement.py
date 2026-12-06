"""Final enforcement: the ONLY place a verdict is decided.

Precedence (each point is covered by a test):
 1. A mandatory deterministic finding always yields VIOLATION. No ML/LLM score, absent or
    present, high or low, can lower it. Probabilistic layers can only ADD findings.
 2. ML findings are never mandatory; LLM findings are additionally capped below the
    VIOLATION threshold, so an LLM alone can at most request human review. They only
    speak when no mandatory rule fired (see _deterministic_first).
 3. Non-mandatory candidates are decided by confidence: >= violation -> VIOLATION,
    >= review -> NEEDS_REVIEW (uncertainty is escalated, not guessed), below -> dropped.
 4. COMPLIANT verdicts carry no findings.
"""

import dataclasses

from voiceguard.detection.evidence import build_evidence
from voiceguard.detection.pack import PolicyPack
from voiceguard.detection.scoring import risk_score
from voiceguard.detection.types import Candidate, PreparedConversation
from voiceguard.domain.enums import Decision, Layer
from voiceguard.domain.models import Finding, Verdict
from voiceguard.errors import InvariantViolationError

_EPS = 0.01


def _sanitize(candidates: list[Candidate], violation_threshold: float) -> list[Candidate]:
    out: list[Candidate] = []
    for c in candidates:
        if c.layer == Layer.ML and c.mandatory:
            raise InvariantViolationError(f"{c.rule_id}: an ML candidate cannot be mandatory")
        if c.layer == Layer.LLM:
            c = dataclasses.replace(
                c, mandatory=False, confidence=min(c.confidence, violation_threshold - _EPS)
            )
        out.append(c)
    return out


def _deterministic_first(candidates: list[Candidate]) -> list[Candidate]:
    """Probabilistic layers are a safety net for when the rules are silent.

    Once a mandatory deterministic rule has fired the call is already a VIOLATION; extra
    low-confidence ML/LLM findings could not change that and measurably only added
    mis-attributed categories (117 spurious attributions on held-out templates), so they
    are ignored in that case."""
    if any(c.layer == Layer.DETERMINISTIC and c.mandatory for c in candidates):
        return [c for c in candidates if c.layer == Layer.DETERMINISTIC]
    return candidates


def enforce(
    candidates: list[Candidate],
    prepared: PreparedConversation,
    pack: PolicyPack,
    ruleset_version: str,
) -> Verdict:
    t = pack.thresholds
    cands = _deterministic_first(_sanitize(candidates, t.violation))
    kept = [c for c in cands if c.mandatory or c.confidence >= t.review]
    dropped = [c for c in cands if c not in kept]

    decisive = [c for c in kept if c.mandatory or c.confidence >= t.violation]
    if decisive:
        decision = Decision.VIOLATION
    elif kept:
        decision = Decision.NEEDS_REVIEW
    else:
        decision = Decision.COMPLIANT

    conversation = prepared.conversation
    ordered = sorted(kept, key=lambda c: (-int(c.severity), -c.confidence, c.rule_id))
    findings = [
        Finding(
            rule_id=c.rule_id,
            category=c.category,
            severity=c.severity,
            confidence=min(1.0, max(0.0, c.confidence)),
            layer=c.layer,
            is_mandatory=c.mandatory,
            explanation=c.explanation,
            evidence=build_evidence(conversation, c),
        )
        for c in ordered
    ]

    if decision == Decision.COMPLIANT:
        # Confidence in "compliant" = 1 - the strongest sub-threshold suspicion. It cannot
        # express the chance that a rule simply missed something (see docs/DESIGN.md).
        confidence = min(0.99, 1.0 - max((c.confidence for c in dropped), default=0.0))
    elif decision == Decision.VIOLATION:
        confidence = max(c.confidence for c in decisive)
    else:
        confidence = max(c.confidence for c in kept)

    return Verdict(
        conversation_id=conversation.conversation_id,
        ruleset_version=ruleset_version,
        decision=decision,
        risk_score=risk_score(kept),
        severity=max((c.severity for c in kept), default=None),
        confidence=min(1.0, max(0.0, confidence)),
        findings=findings,
    )
