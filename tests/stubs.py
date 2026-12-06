"""Test evaluators with controllable behaviour."""

import threading
from collections import Counter
from collections.abc import Callable

from voiceguard.domain.enums import Category, Decision, Layer, Severity
from voiceguard.domain.models import Conversation, Evidence, Finding, Verdict


def compliant(conv: Conversation, ruleset: str) -> Verdict:
    return Verdict(
        conversation_id=conv.conversation_id, ruleset_version=ruleset, decision=Decision.COMPLIANT,
        risk_score=0.0, severity=None, confidence=0.9, findings=[],
    )  # fmt: skip


def violating(conv: Conversation, ruleset: str, *, snippet: str | None = None) -> Verdict:
    text = conv.turns[0].text
    end = min(5, len(text))
    ev = Evidence(turn_index=0, char_start=0, char_end=end, snippet=snippet or text[:end])
    finding = Finding(
        rule_id="TEST-1", category=Category.SENSITIVE_DATA_EXPOSURE, severity=Severity.HIGH,
        confidence=0.9, layer=Layer.DETERMINISTIC, is_mandatory=True, explanation="test", evidence=[ev],
    )  # fmt: skip
    return Verdict(
        conversation_id=conv.conversation_id, ruleset_version=ruleset, decision=Decision.VIOLATION,
        risk_score=0.9, severity=Severity.HIGH, confidence=0.9, findings=[finding],
    )  # fmt: skip


def needs_review(conv: Conversation, ruleset: str) -> Verdict:
    return Verdict(
        conversation_id=conv.conversation_id, ruleset_version=ruleset, decision=Decision.NEEDS_REVIEW,
        risk_score=0.5, severity=None, confidence=0.5, findings=[],
    )  # fmt: skip


class StubEvaluator:
    """Wraps a function; counts calls per conversation (thread-safe)."""

    def __init__(self, ruleset: str, fn: Callable[[Conversation, str, int], Verdict]) -> None:
        self.ruleset_version = ruleset
        self._fn = fn
        self._lock = threading.Lock()
        self.calls: Counter[str] = Counter()

    def evaluate(self, conversation: Conversation) -> Verdict:
        with self._lock:
            self.calls[conversation.conversation_id] += 1
            n = self.calls[conversation.conversation_id]
        return self._fn(conversation, self.ruleset_version, n)
