"""Shared detection types: what every detector (rule, ML, LLM) produces."""

from dataclasses import dataclass

from voiceguard.detection.normalize import NormalizedText, normalize
from voiceguard.domain.enums import Category, Layer, Severity
from voiceguard.domain.models import Conversation

MAX_EVIDENCE_SPANS = 10


@dataclass(frozen=True)
class Span:
    """A character range in the ORIGINAL text of one turn."""

    turn_index: int
    start: int
    end: int


@dataclass(frozen=True)
class Candidate:
    """A detector's claim, before scoring and enforcement.

    Detectors only emit candidates. They never decide the verdict: classification (scoring)
    and enforcement (precedence + final decision) are separate stages.
    """

    rule_id: str
    category: Category
    severity: Severity
    confidence: float
    layer: Layer
    mandatory: bool
    explanation: str
    spans: tuple[Span, ...]
    occurrences: int = 1  # distinct turns showing the behaviour (repetition raises risk)


@dataclass(frozen=True)
class PreparedConversation:
    conversation: Conversation
    norm: tuple[NormalizedText, ...]

    @classmethod
    def prepare(cls, conversation: Conversation) -> "PreparedConversation":
        return cls(conversation, tuple(normalize(t.text) for t in conversation.turns))
