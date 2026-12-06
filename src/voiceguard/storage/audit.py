"""Append-only, hash-chained audit log.

entry_hash = SHA-256(prev_hash | submission_id | event_type | canonical payload | created_at)

Tampering with, removing or reordering any entry breaks every later hash, which
verify_chain() detects. The triggers in schema.py additionally block UPDATE/DELETE.

Callers must invoke append_audit inside the same transaction as the state change it
records; with BEGIN IMMEDIATE (see db.py) the "read tail, insert next" step is serialised.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, insert, select

from voiceguard.errors import InvariantViolationError
from voiceguard.storage.schema import audit_log
from voiceguard.timeutil import utc_now_iso

GENESIS_HASH = "0" * 64


def _entry_hash(
    prev_hash: str, submission_id: int, event_type: str, payload_json: str, created_at: str
) -> str:
    material = "|".join((prev_hash, str(submission_id), event_type, payload_json, created_at))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def append_audit(
    conn: Connection, submission_id: int, event_type: str, payload: dict[str, Any]
) -> int:
    tail = conn.execute(
        select(audit_log.c.entry_hash).order_by(audit_log.c.id.desc()).limit(1)
    ).scalar_one_or_none()
    prev_hash = tail if tail is not None else GENESIS_HASH
    payload_json = _canonical(payload)
    created_at = utc_now_iso()
    result = conn.execute(
        insert(audit_log).values(
            submission_id=submission_id,
            event_type=event_type,
            payload=payload_json,
            prev_hash=prev_hash,
            entry_hash=_entry_hash(prev_hash, submission_id, event_type, payload_json, created_at),
            created_at=created_at,
        )
    )
    pk = result.inserted_primary_key
    if pk is None:
        raise InvariantViolationError("audit insert returned no primary key")
    return int(pk[0])


@dataclass(frozen=True)
class ChainVerification:
    ok: bool
    entries_checked: int
    first_bad_id: int | None = None


def verify_chain(conn: Connection) -> ChainVerification:
    prev = GENESIS_HASH
    count = 0
    rows = conn.execute(select(audit_log).order_by(audit_log.c.id))
    for row in rows:
        expected = _entry_hash(prev, row.submission_id, row.event_type, row.payload, row.created_at)
        if row.prev_hash != prev or row.entry_hash != expected:
            return ChainVerification(ok=False, entries_checked=count, first_bad_id=row.id)
        prev = row.entry_hash
        count += 1
    return ChainVerification(ok=True, entries_checked=count)
