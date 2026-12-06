"""Content hashing and idempotency keys.

The idempotency key is what makes duplicate submissions collapse to one record:
the same conversation content evaluated under the same ruleset is the same work.
Metadata is deliberately excluded so a re-send with a different trace id still dedupes.
"""

import hashlib
import json

from voiceguard.domain.models import Conversation

_SEP = "\x1f"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_hash(conversation: Conversation) -> str:
    canonical = json.dumps(
        [[t.role.value, t.text] for t in conversation.turns],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return _sha256(canonical)


def idempotency_key(conversation_id: str, content_digest: str, ruleset_version: str) -> str:
    return _sha256(_SEP.join(("conv", conversation_id, content_digest, ruleset_version)))


def raw_content_hash(raw_payload: str) -> str:
    """For records too malformed to parse into a Conversation."""
    return _sha256(raw_payload)


def raw_idempotency_key(raw_digest: str, ruleset_version: str) -> str:
    return _sha256(_SEP.join(("raw", raw_digest, ruleset_version)))
