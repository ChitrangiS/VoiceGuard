"""Cross-checks between a Verdict and the Conversation it claims to describe.

Pydantic validates a Verdict in isolation; only here can we check that cited evidence
really exists in the transcript. Failing this is a bug in an evaluator, never user error.
"""

from voiceguard.domain.models import Conversation, Verdict
from voiceguard.errors import InvariantViolationError


def validate_verdict_against_conversation(
    verdict: Verdict, conversation: Conversation, *, ruleset_version: str
) -> None:
    if verdict.conversation_id != conversation.conversation_id:
        raise InvariantViolationError("verdict is for a different conversation")
    if verdict.ruleset_version != ruleset_version:
        raise InvariantViolationError(
            f"verdict ruleset {verdict.ruleset_version!r} != submission ruleset {ruleset_version!r}"
        )
    for finding in verdict.findings:
        for ev in finding.evidence:
            if ev.turn_index >= len(conversation.turns):
                raise InvariantViolationError(f"{finding.rule_id}: evidence turn out of range")
            text = conversation.turns[ev.turn_index].text
            if ev.char_end > len(text) or text[ev.char_start : ev.char_end] != ev.snippet:
                raise InvariantViolationError(
                    f"{finding.rule_id}: evidence span does not match transcript text"
                )
