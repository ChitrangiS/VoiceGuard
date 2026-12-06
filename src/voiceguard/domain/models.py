"""Canonical, strict domain models.

Ingestion (Phase 2) is lenient and maps many input shapes onto these. Everything
downstream can then rely on them. Several system invariants are encoded here so they
cannot be violated by construction (e.g. a Finding without evidence cannot exist).
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voiceguard.domain.enums import Category, Decision, Layer, Role, Severity


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Turn(_Frozen):
    index: int = Field(ge=0)
    role: Role
    text: str


class Conversation(_Frozen):
    conversation_id: str = Field(min_length=1, max_length=128)
    turns: list[Turn] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("conversation_id")
    @classmethod
    def _no_surrounding_whitespace(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("conversation_id must not be blank")
        return stripped

    @model_validator(mode="after")
    def _contiguous_turn_indexes(self) -> "Conversation":
        if [t.index for t in self.turns] != list(range(len(self.turns))):
            raise ValueError("turn indexes must be contiguous and start at 0")
        return self


class Evidence(_Frozen):
    """A character span inside one turn's text that supports a finding."""

    turn_index: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int
    snippet: str = Field(min_length=1)

    @model_validator(mode="after")
    def _span_is_non_empty(self) -> "Evidence":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class Finding(_Frozen):
    rule_id: str = Field(min_length=1)
    category: Category
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    layer: Layer
    is_mandatory: bool
    explanation: str = Field(min_length=1)
    # Invariant: every violation has supporting evidence. min_length=1 makes an
    # evidence-free Finding unrepresentable.
    evidence: list[Evidence] = Field(min_length=1)


class Verdict(_Frozen):
    conversation_id: str
    ruleset_version: str
    decision: Decision
    risk_score: float = Field(ge=0.0, le=1.0)
    severity: Severity | None
    confidence: float = Field(ge=0.0, le=1.0)
    findings: list[Finding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _internally_consistent(self) -> "Verdict":
        if self.decision == Decision.VIOLATION and not self.findings:
            raise ValueError("a VIOLATION verdict requires at least one finding")
        if self.decision == Decision.COMPLIANT and self.findings:
            raise ValueError("a COMPLIANT verdict cannot carry findings")
        expected = max((f.severity for f in self.findings), default=None)
        if self.severity != expected:
            raise ValueError("verdict severity must equal the maximum finding severity")
        return self
