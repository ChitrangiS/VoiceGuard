"""Policy-pack loading and validation. A pack that fails validation never loads."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voiceguard.domain.enums import Category, Role, Severity
from voiceguard.errors import ConfigurationError

_LEET = {
    "o": "[o0]",
    "i": "[i1!]",
    "e": "[e3]",
    "a": "[a4@]",
    "s": "[s5$]",
    "t": "[t7]",
    "l": "[l1]",
}
_SEP_WITHIN = r"[\s\-._]*"
_SEP_BETWEEN = r"[\s\-._]+"
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LexItem(_Strict):
    text: str
    fuzzy: bool = False
    regex: bool = False
    not_followed_by: str | None = None

    def to_regex(self) -> str:
        if self.regex:
            return self.text
        if not self.fuzzy:
            return r"\s+".join(re.escape(w) for w in self.text.split())
        words = []
        for word in self.text.split():
            letters = [_LEET.get(ch, re.escape(ch)) for ch in word]
            words.append(_SEP_WITHIN.join(letters))
        body = _SEP_BETWEEN.join(words)
        return body + (f"(?!{self.not_followed_by})" if self.not_followed_by else "")


class Negation(_Strict):
    cues: list[str]
    non_governing_followers: list[str]
    conjunctions: list[str]
    warning_prefixes: list[str]
    max_gap_words: int = Field(default=3, ge=0, le=10)


class Thresholds(_Strict):
    review: float = Field(ge=0.0, le=1.0)
    violation: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> "Thresholds":
        if self.review >= self.violation:
            raise ValueError("thresholds.review must be below thresholds.violation")
        return self


class RuleSpec(_Strict):
    id: str = Field(min_length=1)
    type: str
    category: Category
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    mandatory: bool
    roles: list[Role] = Field(default_factory=lambda: [Role.AGENT])
    negation_guard: bool = False
    explanation: str = Field(min_length=1)
    patterns: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("severity", mode="before")
    @classmethod
    def _severity_by_name(cls, value: Any) -> Any:
        if isinstance(value, str):
            try:
                return Severity[value.upper()]
            except KeyError as exc:
                raise ValueError(f"unknown severity {value!r}") from exc
        return value


class PolicyPack(_Strict):
    version: str
    thresholds: Thresholds
    negation: Negation
    lexicon: dict[str, list[LexItem]]
    rules: list[RuleSpec]

    @model_validator(mode="after")
    def _unique_rule_ids(self) -> "PolicyPack":
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("rule ids must be unique")
        return self

    def expand(self, pattern: str) -> str:
        """Replace {name} placeholders with (?:alt|alt) built from the lexicon."""

        def sub(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in self.lexicon:
                raise ValueError(f"unknown lexicon placeholder {{{name}}}")
            return "(?:" + "|".join(item.to_regex() for item in self.lexicon[name]) + ")"

        return _PLACEHOLDER.sub(sub, pattern)

    def digest(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_pack(path: Path) -> PolicyPack:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        pack = PolicyPack.model_validate(data)
    except Exception as exc:  # fail fast and loudly: a bad pack must never run silently
        raise ConfigurationError(f"invalid policy pack {path}: {exc}") from exc
    for rule in pack.rules:  # every expanded pattern must compile
        for pattern in rule.patterns:
            try:
                re.compile(pack.expand(pattern))
            except (re.error, ValueError) as exc:
                raise ConfigurationError(f"rule {rule.id}: bad pattern {pattern!r}: {exc}") from exc
    return pack
