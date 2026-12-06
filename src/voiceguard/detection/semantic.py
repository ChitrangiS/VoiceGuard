"""Layer L3 contract: an OPTIONAL semantic judge (e.g. an LLM).

It is advisory by construction: enforcement caps its confidence below the VIOLATION
threshold and strips its mandatory flag, so it can raise a case for human review but can
never create a violation alone, and can never remove a deterministic finding. No judge is
shipped or required: the system is fully functional without one.
"""

from typing import Protocol

from voiceguard.detection.types import Candidate, PreparedConversation


class SemanticJudge(Protocol):
    def judge(self, prepared: PreparedConversation) -> list[Candidate]: ...


class NullJudge:
    def judge(self, prepared: PreparedConversation) -> list[Candidate]:
        return []
