import pytest
from pydantic import ValidationError

from voiceguard.domain.enums import Category, Decision, Layer, Role, Severity
from voiceguard.domain.models import Conversation, Evidence, Finding, Turn, Verdict


def _evidence() -> Evidence:
    return Evidence(turn_index=0, char_start=0, char_end=4, snippet="abcd")


def _finding(severity: Severity = Severity.HIGH) -> Finding:
    return Finding(
        rule_id="R1",
        category=Category.SENSITIVE_DATA_EXPOSURE,
        severity=severity,
        confidence=0.9,
        layer=Layer.DETERMINISTIC,
        is_mandatory=True,
        explanation="x",
        evidence=[_evidence()],
    )


def _verdict(**overrides: object) -> Verdict:
    base: dict[str, object] = dict(
        conversation_id="c1",
        ruleset_version="0.1.0",
        decision=Decision.VIOLATION,
        risk_score=0.8,
        severity=Severity.HIGH,
        confidence=0.9,
        findings=[_finding()],
    )
    base.update(overrides)
    return Verdict(**base)  # type: ignore[arg-type]


def test_valid_conversation_and_id_is_stripped() -> None:
    c = Conversation(conversation_id="  abc  ", turns=[Turn(index=0, role=Role.AGENT, text="hi")])
    assert c.conversation_id == "abc"


@pytest.mark.parametrize("cid", ["", "   ", "x" * 129])
def test_bad_conversation_id(cid: str) -> None:
    with pytest.raises(ValidationError):
        Conversation(conversation_id=cid, turns=[Turn(index=0, role=Role.AGENT, text="hi")])


def test_empty_turns_rejected() -> None:
    with pytest.raises(ValidationError):
        Conversation(conversation_id="c", turns=[])


def test_turn_indexes_must_be_contiguous() -> None:
    with pytest.raises(ValidationError):
        Conversation(
            conversation_id="c",
            turns=[
                Turn(index=0, role=Role.AGENT, text="a"),
                Turn(index=2, role=Role.CUSTOMER, text="b"),
            ],
        )


def test_extra_fields_forbidden_and_models_frozen() -> None:
    with pytest.raises(ValidationError):
        Turn(index=0, role=Role.AGENT, text="a", surprise=1)  # type: ignore[call-arg]
    turn = Turn(index=0, role=Role.AGENT, text="a")
    with pytest.raises(ValidationError):
        turn.text = "b"  # type: ignore[misc]


@pytest.mark.parametrize("start,end", [(5, 5), (5, 3)])
def test_evidence_span_must_be_non_empty(start: int, end: int) -> None:
    with pytest.raises(ValidationError):
        Evidence(turn_index=0, char_start=start, char_end=end, snippet="x")


def test_invariant_finding_requires_evidence() -> None:
    """Invariant: a violation without supporting evidence cannot exist."""
    with pytest.raises(ValidationError):
        Finding(
            rule_id="R1",
            category=Category.PROMPT_INJECTION,
            severity=Severity.LOW,
            confidence=0.5,
            layer=Layer.ML,
            is_mandatory=False,
            explanation="x",
            evidence=[],
        )


@pytest.mark.parametrize("conf", [-0.01, 1.01])
def test_confidence_bounds(conf: float) -> None:
    with pytest.raises(ValidationError):
        _verdict(confidence=conf)


def test_verdict_consistency_rules() -> None:
    assert _verdict().decision == Decision.VIOLATION
    with pytest.raises(ValidationError):
        _verdict(findings=[])  # VIOLATION needs findings
    with pytest.raises(ValidationError):
        _verdict(decision=Decision.COMPLIANT)  # COMPLIANT cannot carry findings
    with pytest.raises(ValidationError):
        _verdict(severity=Severity.LOW)  # must equal max finding severity
    ok = _verdict(decision=Decision.COMPLIANT, findings=[], severity=None, risk_score=0.0)
    assert ok.severity is None
