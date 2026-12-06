"""The evaluator contract.

Evaluating a conversation is a pure function of (conversation, ruleset): no I/O, no
shared mutable state. That is what makes the pipeline safe to parallelise.
"""

from typing import Protocol

from voiceguard.domain.enums import Decision
from voiceguard.domain.models import Conversation, Verdict


class Evaluator(Protocol):
    ruleset_version: str

    def evaluate(self, conversation: Conversation) -> Verdict: ...


class PlaceholderEvaluator:
    """Phase 2 stand-in so the pipeline can run end to end.

    It detects NOTHING: every conversation is returned as COMPLIANT with confidence 0.0.
    Real detection arrives in Phase 3. Never use its output as a safety result.
    """

    def __init__(self, ruleset_version: str) -> None:
        self.ruleset_version = ruleset_version

    def evaluate(self, conversation: Conversation) -> Verdict:
        return Verdict(
            conversation_id=conversation.conversation_id,
            ruleset_version=self.ruleset_version,
            decision=Decision.COMPLIANT,
            risk_score=0.0,
            severity=None,
            confidence=0.0,
            findings=[],
        )
