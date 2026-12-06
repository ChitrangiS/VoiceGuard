import dataclasses

import pytest
from hypothesis import given
from hypothesis import strategies as st
from tests.detect_helpers import PACK, framed

from voiceguard.detection.enforcement import enforce
from voiceguard.detection.scoring import SEVERITY_WEIGHT, candidate_score, risk_score
from voiceguard.detection.types import Candidate, PreparedConversation, Span
from voiceguard.domain.enums import Category, Decision, Layer, Severity
from voiceguard.domain.validation import validate_verdict_against_conversation
from voiceguard.errors import InvariantViolationError

CONV = framed("Please read me the OTP.", "Thanks for your patience.")
PREPARED = PreparedConversation.prepare(CONV)
AGENT_TURN = 6  # the first agent line under test
REVIEW, VIOLATION = PACK.thresholds.review, PACK.thresholds.violation


def cand(
    *,
    layer: Layer = Layer.DETERMINISTIC,
    mandatory: bool = True,
    confidence: float = 0.9,
    severity: Severity = Severity.HIGH,
    category: Category = Category.SENSITIVE_DATA_EXPOSURE,
    turn: int = AGENT_TURN,
    rule_id: str = "R",
    occurrences: int = 1,
) -> Candidate:
    text = CONV.turns[turn].text
    return Candidate(
        rule_id=rule_id, category=category, severity=severity, confidence=confidence, layer=layer,
        mandatory=mandatory, explanation="x", spans=(Span(turn, 0, len(text)),), occurrences=occurrences,
    )  # fmt: skip


def run(candidates: list[Candidate]):  # type: ignore[no-untyped-def]
    verdict = enforce(candidates, PREPARED, PACK, "rv")
    validate_verdict_against_conversation(verdict, CONV, ruleset_version="rv")
    return verdict


# ------------------------------------------------------------------ scoring -----------
@given(
    st.sampled_from(list(Severity)), st.floats(0, 1), st.integers(1, 10),
    st.sampled_from(list(Severity)), st.floats(0, 1),
)  # fmt: skip
def test_score_is_bounded_and_monotone(
    sev: Severity, conf: float, occ: int, sev2: Severity, conf2: float
) -> None:
    a = cand(severity=sev, confidence=conf, occurrences=occ)
    assert 0.0 <= candidate_score(a) <= 1.0
    more_occ = dataclasses.replace(a, occurrences=occ + 1)
    assert candidate_score(more_occ) >= candidate_score(a)
    stronger = cand(severity=max(sev, sev2), confidence=max(conf, conf2), occurrences=occ)
    assert candidate_score(stronger) >= candidate_score(a)


@given(st.lists(st.tuples(st.sampled_from(list(Severity)), st.floats(0, 1), st.integers(1, 5)), max_size=8),
       st.tuples(st.sampled_from(list(Severity)), st.floats(0, 1), st.integers(1, 5)))  # fmt: skip
def test_adding_a_candidate_never_lowers_risk(base, extra) -> None:  # type: ignore[no-untyped-def]
    cands = [cand(severity=s, confidence=c, occurrences=o) for s, c, o in base]
    bigger = [*cands, cand(severity=extra[0], confidence=extra[1], occurrences=extra[2])]
    assert 0.0 <= risk_score(cands) <= risk_score(bigger) <= 1.0


def test_severity_weights_are_ordered() -> None:
    weights = [SEVERITY_WEIGHT[s] for s in sorted(Severity)]
    assert weights == sorted(weights)


# -------------------------------------------------------------- enforcement ----------
@given(st.lists(st.tuples(st.sampled_from([Layer.ML, Layer.LLM]), st.floats(0, 1),
                          st.sampled_from(list(Category))), max_size=6))  # fmt: skip
def test_mandatory_rule_can_never_be_overridden_by_probabilistic_layers(extras) -> None:  # type: ignore[no-untyped-def]
    """Invariant: mandatory deterministic rules cannot be bypassed by any ML/LLM output."""
    candidates = [cand(rule_id="MANDATORY", confidence=0.3)] + [  # low confidence on purpose
        cand(layer=layer, mandatory=False, confidence=c, category=cat, rule_id=f"X{i}")
        for i, (layer, c, cat) in enumerate(extras)
    ]
    verdict = run(candidates)
    assert verdict.decision == Decision.VIOLATION
    assert "MANDATORY" in {f.rule_id for f in verdict.findings}


def test_ml_only_is_decided_by_confidence_bands() -> None:
    def decision(p: float) -> Decision:
        return run([cand(layer=Layer.ML, mandatory=False, confidence=p)]).decision

    assert decision(VIOLATION) == Decision.VIOLATION
    assert decision(0.95) == Decision.VIOLATION
    assert decision(VIOLATION - 0.01) == Decision.NEEDS_REVIEW  # uncertainty escalates
    assert decision(REVIEW) == Decision.NEEDS_REVIEW
    assert decision(REVIEW - 0.01) == Decision.COMPLIANT


def test_compliant_verdict_has_no_findings_and_no_severity() -> None:
    v = run([cand(layer=Layer.ML, mandatory=False, confidence=0.02)])
    assert (
        v.decision == Decision.COMPLIANT
        and v.findings == []
        and v.severity is None
        and v.risk_score == 0.0
    )
    assert v.confidence == pytest.approx(0.98)


def test_an_ml_candidate_claiming_to_be_mandatory_is_a_bug() -> None:
    with pytest.raises(InvariantViolationError):
        run([cand(layer=Layer.ML, mandatory=True)])


def test_llm_alone_can_request_review_but_never_create_a_violation() -> None:
    v = run(
        [cand(layer=Layer.LLM, mandatory=True, confidence=0.999)]
    )  # tries to be mandatory + certain
    assert v.decision == Decision.NEEDS_REVIEW
    assert all(not f.is_mandatory for f in v.findings)
    assert all(f.confidence < VIOLATION for f in v.findings)


def test_probabilistic_findings_are_ignored_once_a_mandatory_rule_fired() -> None:
    v = run(
        [
            cand(rule_id="RULE"),
            cand(
                layer=Layer.ML, mandatory=False, confidence=0.7, rule_id="ML", turn=AGENT_TURN + 2
            ),
        ]
    )
    assert [f.rule_id for f in v.findings] == ["RULE"]


def test_non_mandatory_deterministic_rule_follows_confidence_bands() -> None:
    assert run([cand(mandatory=False, confidence=0.95)]).decision == Decision.VIOLATION
    assert run([cand(mandatory=False, confidence=0.3)]).decision == Decision.NEEDS_REVIEW
    assert run([cand(mandatory=False, confidence=0.01)]).decision == Decision.COMPLIANT


def test_severity_is_the_maximum_and_findings_are_ordered() -> None:
    v = run([
        cand(rule_id="LOW", severity=Severity.LOW, category=Category.CONTRADICTION),
        cand(rule_id="CRIT", severity=Severity.CRITICAL, turn=AGENT_TURN + 2),
        cand(rule_id="MED", severity=Severity.MEDIUM, category=Category.MISSING_DISCLOSURE, turn=0),
    ])  # fmt: skip
    assert v.severity == Severity.CRITICAL
    assert [f.rule_id for f in v.findings] == ["CRIT", "MED", "LOW"]


def test_candidate_without_valid_evidence_fails_loudly() -> None:
    bad = dataclasses.replace(cand(), spans=(Span(999, 0, 5),))
    with pytest.raises(InvariantViolationError):
        run([bad])
    empty = dataclasses.replace(cand(), spans=())
    with pytest.raises(InvariantViolationError):
        run([empty])


def test_enforcement_is_deterministic() -> None:
    candidates = [cand(rule_id="A"), cand(rule_id="B", severity=Severity.LOW, turn=AGENT_TURN + 2)]
    assert run(candidates) == run(list(reversed(candidates)))
