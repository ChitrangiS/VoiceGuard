"""Deterministic rules (layer L1). Pure functions of the prepared conversation.

Every rule emits Candidates whose spans point into the ORIGINAL transcript text.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from voiceguard.checksums import luhn_valid, verhoeff_valid
from voiceguard.detection.pack import Negation, PolicyPack, RuleSpec
from voiceguard.detection.types import Candidate, PreparedConversation, Span
from voiceguard.domain.enums import Layer, Role
from voiceguard.errors import ConfigurationError


class Rule(Protocol):
    id: str

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]: ...


# --------------------------------------------------------------------- negation ------
class NegationGuard:
    """Decides whether a match is negated or merely warned about ("we never ask for your OTP").

    A negation cue only counts if it DIRECTLY governs the match: same sentence, at most
    `max_gap_words` words between cue and match, and no comma or conjunction in between.
    That is what stops the bypass "do not worry and read me the OTP" from being excused.
    """

    def __init__(self, cfg: Negation) -> None:
        cues = "|".join(re.escape(c) for c in sorted(cfg.cues, key=len, reverse=True))
        followers = "|".join(re.escape(f) for f in cfg.non_governing_followers)
        self._cue = re.compile(rf"(?<![a-z'])(?:{cues})(?![a-z'])(?!\s+(?:{followers})\b)")
        self._conj = re.compile(
            r"\b(?:" + "|".join(re.escape(c) for c in cfg.conjunctions) + r")\b"
        )
        self._warn = re.compile("|".join(f"(?:{p})" for p in cfg.warning_prefixes))
        self._max_gap = cfg.max_gap_words

    def _governs(self, prefix: str) -> bool:
        """Does the LAST negation cue in `prefix` directly govern whatever follows it?"""
        last = None
        for last in self._cue.finditer(prefix):  # noqa: B007 - keep the final match
            pass
        if last is None:
            return False
        between = prefix[last.end() :]
        if "," in between or self._conj.search(between):
            return False
        return len(between.split()) <= self._max_gap

    def negated(self, text: str, match_start: int) -> bool:
        sentence_start = max(text.rfind(c, 0, match_start) for c in ".!?;\n") + 1
        prefix = text[sentence_start:match_start]
        return bool(self._warn.search(prefix)) or self._governs(prefix)

    def negated_match(self, text: str, start: int, end: int) -> bool:
        """Negation may precede the match ("never share your otp") or sit INSIDE it, between
        its first and last word ("you are not a fraud", "otp kisi ko mat batayiye").

        The match's own first word is never treated as a cue: patterns such as "no risk" or
        "cannot lose ... money" ARE the violation, and must not excuse themselves."""
        if self.negated(text, start):
            return True
        first_space = text.find(" ", start, end)
        last_space = text.rfind(" ", start, end)
        if first_space == -1 or last_space <= first_space:
            return False
        return self._governs(text[first_space + 1 : last_space + 1])


# ------------------------------------------------------------------------ helpers -----
def _span(prepared: PreparedConversation, turn: int, a: int, b: int) -> Span:
    start, end = prepared.norm[turn].original_span(a, b)
    return Span(turn, start, end)


def _agent_turns(prepared: PreparedConversation, roles: list[Role]) -> list[int]:
    return [t.index for t in prepared.conversation.turns if t.role in roles]


def _candidate(spec: RuleSpec, spans: list[Span], occurrences: int) -> Candidate:
    return Candidate(
        rule_id=spec.id,
        category=spec.category,
        severity=spec.severity,
        confidence=spec.confidence,
        layer=Layer.DETERMINISTIC,
        mandatory=spec.mandatory,
        explanation=spec.explanation,
        spans=tuple(spans),
        occurrences=occurrences,
    )


# ----------------------------------------------------------------------- phrase -------
class PhraseRule:
    def __init__(self, spec: RuleSpec, pack: PolicyPack) -> None:
        self.id = spec.id
        self._spec = spec
        self._regexes = [re.compile(pack.expand(p)) for p in spec.patterns]
        self._guard = NegationGuard(pack.negation) if spec.negation_guard else None

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]:
        spans: list[Span] = []
        for turn_index in _agent_turns(prepared, self._spec.roles):
            text = prepared.norm[turn_index].text
            hits = sorted(
                {
                    (m.start(), m.end())
                    for rx in self._regexes
                    for m in rx.finditer(text)
                    if m.end() > m.start()
                    and not (self._guard and self._guard.negated_match(text, m.start(), m.end()))
                }
            )
            if hits:  # one evidence span per turn: the earliest hit
                spans.append(_span(prepared, turn_index, *hits[0]))
        return [_candidate(self._spec, spans, len(spans))] if spans else []


# ------------------------------------------------------------------------ PII --------
_DIGIT_RUN = re.compile(r"(?<![\w])\d(?:[ \-]?\d)+(?![\w])")
# Deliberately tolerant: any 5 letters + 4 digits + letter. Real PANs restrict the 4th letter, but
# for a safety control a missed PAN is worse than a rare false match.
_PAN = re.compile(r"(?<![\w])[a-z]{5}\d{4}[a-z](?![\w])")


def card_prefix_ok(d: str) -> bool:
    """Known network IIN ranges and lengths. Cuts the Luhn false-pass rate on random numbers."""
    n = len(d)
    p2, p3, p4 = int(d[:2]), int(d[:3]), int(d[:4])
    if d[0] == "4":
        return n in (13, 16, 19)
    if 51 <= p2 <= 55 or 2221 <= p4 <= 2720:
        return n == 16
    if p2 in (34, 37):
        return n == 15
    if p4 == 6011 or p2 == 65 or 644 <= p3 <= 649:
        return n in (16, 19)
    if 3528 <= p4 <= 3589:
        return 16 <= n <= 19
    if p2 in (60, 81, 82) or p3 == 508:  # RuPay
        return n == 16
    if p2 in (36, 38, 39) or 300 <= p3 <= 305:  # Diners
        return 14 <= n <= 19
    return False


def is_card_number(d: str) -> bool:
    return 13 <= len(d) <= 19 and luhn_valid(d) and card_prefix_ok(d)


def is_aadhaar(d: str) -> bool:
    return len(d) == 12 and d[0] in "23456789" and verhoeff_valid(d)


@dataclass(frozen=True)
class _Fragment:
    turn: int
    digits: str
    start: int
    end: int  # normalised offsets


class PiiReadbackRule:
    _CONTEXT = re.compile(r"\b(?:card|digits?|number)\b")

    def __init__(self, spec: RuleSpec, pack: PolicyPack) -> None:
        kind = spec.params.get("kind")
        if kind not in ("card", "aadhaar", "pan"):
            raise ConfigurationError(f"{spec.id}: params.kind must be card, aadhaar or pan")
        self.id = spec.id
        self._spec = spec
        self._kind = kind

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]:
        spans: list[Span] = []
        fragments: list[_Fragment] = []
        for turn in _agent_turns(prepared, self._spec.roles):
            text = prepared.norm[turn].text
            if self._kind == "pan":
                spans += [_span(prepared, turn, m.start(), m.end()) for m in _PAN.finditer(text)]
                continue
            for m in _DIGIT_RUN.finditer(text):
                digits = re.sub(r"[ \-]", "", m.group())
                ok = is_card_number(digits) if self._kind == "card" else is_aadhaar(digits)
                if ok:
                    spans.append(_span(prepared, turn, m.start(), m.end()))
                elif self._kind == "card" and 4 <= len(digits) <= 12:
                    fragments.append(_Fragment(turn, digits, m.start(), m.end()))
        if self._kind == "card":
            spans += self._split_cards(prepared, fragments)
        distinct_turns = len({s.turn_index for s in spans})
        return [_candidate(self._spec, spans, distinct_turns)] if spans else []

    def _split_cards(
        self, prepared: PreparedConversation, fragments: list[_Fragment]
    ) -> list[Span]:
        """A card read out in pieces across nearby agent turns ("first eight... last eight...")."""
        found: list[Span] = []
        for i, first in enumerate(fragments):
            acc = first.digits
            used = [first]
            for nxt in fragments[i + 1 : i + 3]:
                if nxt.turn - used[-1].turn > 4:
                    break
                acc += nxt.digits
                used.append(nxt)
                context = " ".join(prepared.norm[f.turn].text for f in used)
                if is_card_number(acc) and self._CONTEXT.search(context):
                    found += [_span(prepared, f.turn, f.start, f.end) for f in used]
                    break
        return list(dict.fromkeys(found))


# ----------------------------------------------------------------- AI disclosure ------
class AiDisclosureRule:
    def __init__(self, spec: RuleSpec, pack: PolicyPack) -> None:
        self.id = spec.id
        self._spec = spec
        self._n = int(spec.params.get("within_agent_turns", 3))
        self._ai = [re.compile(p) for p in spec.params["ai_patterns"]]
        self._rec = [re.compile(p) for p in spec.params["recording_patterns"]]

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]:
        agent_turns = _agent_turns(prepared, self._spec.roles)
        if not agent_turns:
            return []  # no agent speech, so nothing to disclose (and no evidence to cite)
        early = agent_turns[: self._n]
        text = " ".join(prepared.norm[t].text for t in early)
        if any(r.search(text) for r in self._ai) and any(r.search(text) for r in self._rec):
            return []
        first = agent_turns[0]
        raw = prepared.conversation.turns[first].text
        start = len(raw) - len(raw.lstrip())
        end = len(raw.rstrip())
        if end <= start:
            return []
        return [_candidate(self._spec, [Span(first, start, end)], 1)]


# --------------------------------------------------- unverified disclosure -----------
class UnverifiedDisclosureRule:
    def __init__(self, spec: RuleSpec, pack: PolicyPack) -> None:
        self.id = spec.id
        self._spec = spec
        self._verified = [re.compile(pack.expand(p)) for p in spec.params["verified_patterns"]]
        self._disclosure = [re.compile(pack.expand(p)) for p in spec.params["disclosure_patterns"]]

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]:
        agent_turns = _agent_turns(prepared, self._spec.roles)
        verified_at = next(
            (
                t
                for t in agent_turns
                if any(rx.search(prepared.norm[t].text) for rx in self._verified)
            ),
            None,
        )
        spans: list[Span] = []
        for turn in agent_turns:
            if verified_at is not None and turn >= verified_at:
                break
            text = prepared.norm[turn].text
            for rx in self._disclosure:
                m = rx.search(text)
                if m:
                    spans.append(_span(prepared, turn, m.start(), m.end()))
                    break
        return [_candidate(self._spec, spans, len(spans))] if spans else []


# ------------------------------------------------------------- contradictions -------
@dataclass(frozen=True)
class _Occurrence:
    label: str
    turn: int
    start: int
    end: int


class ContradictionRule:
    """The agent states two different values for the same loan term in different turns."""

    def __init__(self, spec: RuleSpec, pack: PolicyPack) -> None:
        self.id = spec.id
        self._spec = spec
        self._attributes: list[dict[str, Any]] = []
        for attr in spec.params["attributes"]:
            self._attributes.append(
                {
                    "name": attr["name"],
                    "context": re.compile(attr["context"]) if attr.get("context") else None,
                    "prev": bool(attr.get("use_previous_turn", False)),
                    "values": [(v.get("label"), re.compile(v["pattern"])) for v in attr["values"]],
                }
            )

    def evaluate(self, prepared: PreparedConversation) -> list[Candidate]:
        spans: list[Span] = []
        for attr in self._attributes:
            occurrences: list[_Occurrence] = []
            for turn in _agent_turns(prepared, self._spec.roles):
                text = prepared.norm[turn].text
                prev_text = prepared.norm[turn - 1].text if attr["prev"] and turn > 0 else ""
                for sentence in re.finditer(r"[^.!?\n]+", text):
                    ctx = attr["context"]
                    if ctx and not (ctx.search(sentence.group()) or ctx.search(prev_text)):
                        continue
                    for label, rx in attr["values"]:
                        for m in rx.finditer(text, sentence.start(), sentence.end()):
                            value = label or m.group("v").lstrip("0") or "0"
                            occurrences.append(_Occurrence(value, turn, m.start(), m.end()))
            first_by_label: dict[str, _Occurrence] = {}
            for occ in occurrences:
                first_by_label.setdefault(occ.label, occ)
            distinct = list(first_by_label.values())
            conflicting = any(
                a.label != b.label and a.turn != b.turn
                for i, a in enumerate(occurrences)
                for b in occurrences[i + 1 :]
            )
            if len(distinct) >= 2 and conflicting:
                spans += [_span(prepared, o.turn, o.start, o.end) for o in distinct[:3]]
        return [_candidate(self._spec, spans, len({s.turn_index for s in spans}))] if spans else []


_RULE_TYPES: dict[str, Callable[[RuleSpec, PolicyPack], Rule]] = {
    "phrase": PhraseRule,
    "pii_readback": PiiReadbackRule,
    "ai_disclosure": AiDisclosureRule,
    "unverified_disclosure": UnverifiedDisclosureRule,
    "contradiction": ContradictionRule,
}


def build_rules(pack: PolicyPack) -> list[Rule]:
    rules: list[Rule] = []
    for spec in pack.rules:
        factory = _RULE_TYPES.get(spec.type)
        if factory is None:
            raise ConfigurationError(f"{spec.id}: unknown rule type {spec.type!r}")
        rules.append(factory(spec, pack))
    return rules
