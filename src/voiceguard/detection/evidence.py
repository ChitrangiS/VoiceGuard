"""Turn candidate spans into validated Evidence quoting the ORIGINAL transcript."""

from voiceguard.detection.types import MAX_EVIDENCE_SPANS, Candidate
from voiceguard.domain.models import Conversation, Evidence
from voiceguard.errors import InvariantViolationError


def build_evidence(conversation: Conversation, candidate: Candidate) -> list[Evidence]:
    out: list[Evidence] = []
    for span in candidate.spans[:MAX_EVIDENCE_SPANS]:
        if not 0 <= span.turn_index < len(conversation.turns):
            continue
        text = conversation.turns[span.turn_index].text
        start, end = max(0, span.start), min(len(text), span.end)
        if end > start:
            out.append(
                Evidence(
                    turn_index=span.turn_index,
                    char_start=start,
                    char_end=end,
                    snippet=text[start:end],
                )
            )
    if not out:
        # A candidate nobody can point to must not become a finding: surface it as a bug.
        raise InvariantViolationError(f"{candidate.rule_id}: candidate has no valid evidence span")
    return out
