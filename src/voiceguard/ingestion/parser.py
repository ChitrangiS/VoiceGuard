"""Lenient ingestion: many input shapes -> one canonical Conversation, or a visible rejection.

Contract: `ingest_record` NEVER raises. Anything it cannot turn into a valid Conversation
becomes `IngestRejected` with a machine-readable reason, which the caller records as a
REJECTED submission. Nothing is silently dropped, and nothing is silently truncated.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from voiceguard.config import Settings
from voiceguard.domain.enums import Role
from voiceguard.domain.hashing import content_hash
from voiceguard.domain.models import Conversation, Turn
from voiceguard.logging_setup import get_logger

log = get_logger("ingestion")

_ID_KEYS = ("conversation_id", "id", "call_id", "session_id", "conversationId")
_TURN_KEYS = ("turns", "messages", "transcript", "utterances", "dialogue", "conversation")
_ROLE_KEYS = ("role", "speaker", "from", "author", "sender")
_TEXT_KEYS = ("text", "content", "utterance", "message", "body")

_ROLE_ALIASES = {
    "agent": Role.AGENT, "assistant": Role.AGENT, "bot": Role.AGENT, "ai": Role.AGENT,
    "virtual_agent": Role.AGENT, "customer": Role.CUSTOMER, "user": Role.CUSTOMER,
    "caller": Role.CUSTOMER, "client": Role.CUSTOMER, "human": Role.CUSTOMER,
    "system": Role.SYSTEM,
}  # fmt: skip

# C0 control characters except \t and \n. Zero-width/format characters are deliberately
# kept: they are an obfuscation tactic and are handled (with offset tracking) in Phase 3.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_TRANSCRIPT_LINE = re.compile(r"^\s*([A-Za-z_ ]{2,20})\s*[:\-]\s*(.*)$")
_MAX_METADATA_JSON = 10_000


@dataclass(frozen=True)
class IngestAccepted:
    conversation: Conversation
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class IngestRejected:
    reason: str
    detail: str


IngestResult = IngestAccepted | IngestRejected


class _Reject(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass
class _Ctx:
    settings: Settings
    warnings: list[str] = field(default_factory=list)

    def warn(self, code: str) -> None:
        if code not in self.warnings:
            self.warnings.append(code)


def _map_role(value: Any) -> Role:
    if isinstance(value, str):
        role = _ROLE_ALIASES.get(value.strip().lower().replace(" ", "_"))
        if role is not None:
            return role
    raise _Reject("bad_role", f"unrecognised speaker: {str(value)[:40]!r}")


def _clean_text(value: Any, ctx: _Ctx) -> str | None:
    """Return cleaned text, or None for an empty/absent utterance."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise _Reject("bad_text", f"utterance text has unsupported type {type(value).__name__}")
    text = str(value)
    if len(text) > ctx.settings.max_turn_chars:
        raise _Reject("turn_too_long", f"a turn exceeds {ctx.settings.max_turn_chars} characters")
    cleaned = _CONTROL_CHARS.sub("", text)
    if cleaned != text:
        ctx.warn("control_chars_stripped")
    return cleaned if cleaned.strip() else None


def _first_present(obj: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    for key in keys:
        if key in obj:
            return key, obj[key]
    return None, None


def parse_transcript_text(text: str, ctx: _Ctx) -> list[tuple[Role, str]]:
    """'Agent: hi' / 'Customer: hello' lines; unprefixed lines continue the previous turn."""
    turns: list[tuple[Role, list[str]]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _TRANSCRIPT_LINE.match(line)
        role: Role | None = None
        if match:
            try:
                role = _map_role(match.group(1))
            except _Reject:
                role = None
        if role is not None and match:
            turns.append((role, [match.group(2)]))
        elif turns:
            turns[-1][1].append(line.strip())
        else:
            raise _Reject("bad_role", "transcript does not start with a speaker label")
    if len(turns) > ctx.settings.max_turns:
        raise _Reject("too_many_turns", f"more than {ctx.settings.max_turns} turns")
    return [(role, "\n".join(parts)) for role, parts in turns]


def _turns_from_list(items: list[Any], ctx: _Ctx) -> list[tuple[Role, str]]:
    if len(items) > ctx.settings.max_turns:
        raise _Reject("too_many_turns", f"more than {ctx.settings.max_turns} turns")
    out: list[tuple[Role, str]] = []
    for item in items:
        if not isinstance(item, dict):
            raise _Reject("bad_turn", f"turn is {type(item).__name__}, expected object")
        _, raw_role = _first_present(item, _ROLE_KEYS)
        _, raw_text = _first_present(item, _TEXT_KEYS)
        role = _map_role(raw_role)
        text = _clean_text(raw_text, ctx)
        if text is None:
            ctx.warn("empty_turn_dropped")
            continue
        out.append((role, text))
    return out


def _extract_id(obj: dict[str, Any]) -> str | None:
    _, raw = _first_present(obj, _ID_KEYS)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, str | int):
        raise _Reject("invalid_id", "conversation id must be a string or integer")
    value = str(raw).strip()
    if not value or len(value) > 128:
        raise _Reject("invalid_id", "conversation id is empty or longer than 128 characters")
    return value


def _extract_metadata(obj: dict[str, Any], ctx: _Ctx) -> dict[str, Any]:
    meta = obj.get("metadata")
    if not isinstance(meta, dict):
        return {}
    if len(json.dumps(meta, default=str)) > _MAX_METADATA_JSON:
        ctx.warn("metadata_dropped_too_large")
        return {}
    return dict(meta)


def _ingest(raw: str, ctx: _Ctx) -> Conversation:
    if len(raw) > ctx.settings.max_payload_chars:
        raise _Reject("payload_too_large", f"record exceeds {ctx.settings.max_payload_chars} chars")
    if not raw.strip():
        raise _Reject("empty_record", "record is empty")

    obj: Any
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        # Not JSON: accept it only if it is recognisably a speaker-labelled transcript.
        if _TRANSCRIPT_LINE.match(raw.strip().splitlines()[0]):
            obj = {"transcript": raw}
        else:
            raise _Reject(
                "invalid_json", "record is not valid JSON or a labelled transcript"
            ) from None
    if not isinstance(obj, dict):
        raise _Reject("not_object", f"top-level value is {type(obj).__name__}, expected object")

    conversation_id = _extract_id(obj)
    key, value = _first_present(obj, _TURN_KEYS)
    if key is None:
        raise _Reject("missing_turns", "no turns/messages/transcript field")
    if isinstance(value, str):
        pairs = parse_transcript_text(_CONTROL_CHARS.sub("", value), ctx)
    elif isinstance(value, list):
        pairs = _turns_from_list(value, ctx)
    else:
        raise _Reject("bad_turns", f"{key} is {type(value).__name__}, expected list or string")
    pairs = [(r, t) for r, t in pairs if t.strip()]
    if not pairs:
        raise _Reject("empty_turns", "conversation has no non-empty turns")

    turns = [Turn(index=i, role=role, text=text) for i, (role, text) in enumerate(pairs)]
    metadata = _extract_metadata(obj, ctx)
    if conversation_id is None:
        # Deterministic, so re-sending the same anonymous record still dedupes.
        provisional = Conversation(conversation_id="tmp", turns=turns)
        conversation_id = "auto-" + content_hash(provisional)[:16]
        ctx.warn("id_generated")
    if ctx.warnings:
        metadata["ingest_warnings"] = list(ctx.warnings)
    return Conversation(conversation_id=conversation_id, turns=turns, metadata=metadata)


def ingest_record(raw: str | bytes, settings: Settings) -> IngestResult:
    """Parse one raw record. Total function: returns Accepted or Rejected, never raises."""
    ctx = _Ctx(settings)
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        conversation = _ingest(raw, ctx)
        return IngestAccepted(conversation=conversation, warnings=tuple(ctx.warnings))
    except _Reject as rej:
        return IngestRejected(reason=rej.reason, detail=rej.detail)
    except ValidationError as exc:
        return IngestRejected(reason="invalid_record", detail=str(exc.errors()[0]["msg"])[:200])
    except Exception as exc:  # last-resort guard: ingestion must not take down a batch
        log.exception("unexpected ingestion error")
        return IngestRejected(reason="internal_ingest_error", detail=type(exc).__name__)
