"""Submission: raw record -> ingest -> idempotent persist (PENDING or REJECTED)."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice

from sqlalchemy import Connection, Engine

from voiceguard.config import Settings
from voiceguard.domain.enums import ProcessingStatus
from voiceguard.domain.hashing import (
    content_hash,
    idempotency_key,
    raw_content_hash,
    raw_idempotency_key,
)
from voiceguard.ingestion.parser import IngestAccepted, ingest_record
from voiceguard.storage.repositories import enqueue_submission

_MAX_STORED_REJECTED_CHARS = 64_000


@dataclass(frozen=True)
class SubmitOutcome:
    submission_id: int
    status: ProcessingStatus
    created: bool
    reason: str | None = None


def submit_record(conn: Connection, raw: str | bytes, settings: Settings) -> SubmitOutcome:
    result = ingest_record(raw, settings)
    if isinstance(result, IngestAccepted):
        conv = result.conversation
        digest = content_hash(conv)
        enq = enqueue_submission(
            conn,
            idempotency_key=idempotency_key(conv.conversation_id, digest, settings.ruleset_version),
            external_conversation_id=conv.conversation_id,
            content_hash=digest,
            ruleset_version=settings.ruleset_version,
            # The canonical form is what gets evaluated; evidence offsets index into it.
            raw_payload=conv.model_dump_json(),
        )
        return SubmitOutcome(enq.submission_id, ProcessingStatus.PENDING, enq.created)

    text = raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
    digest = raw_content_hash(text)
    enq = enqueue_submission(
        conn,
        idempotency_key=raw_idempotency_key(digest, settings.ruleset_version),
        external_conversation_id=None,
        content_hash=digest,
        ruleset_version=settings.ruleset_version,
        raw_payload=text[:_MAX_STORED_REJECTED_CHARS],
        initial_status=ProcessingStatus.REJECTED,
        reason=f"{result.reason}: {result.detail}",
    )
    return SubmitOutcome(enq.submission_id, ProcessingStatus.REJECTED, enq.created, result.reason)


@dataclass
class SubmitSummary:
    total: int = 0
    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0
    reject_reasons: Counter[str] = field(default_factory=Counter)


def submit_records(
    engine: Engine, records: Iterable[str], settings: Settings, *, chunk_size: int = 500
) -> SubmitSummary:
    """Submit a (possibly huge) stream in bounded transactions: memory stays O(chunk_size)
    and each commit amortises the fsync over many records."""
    summary = SubmitSummary()
    iterator = iter(records)
    while chunk := list(islice(iterator, chunk_size)):
        with engine.begin() as conn:
            outcomes = [submit_record(conn, raw, settings) for raw in chunk]
        for out in outcomes:
            summary.total += 1
            if not out.created:
                summary.duplicates += 1
            elif out.status == ProcessingStatus.REJECTED:
                summary.rejected += 1
                summary.reject_reasons[out.reason or "unknown"] += 1
            else:
                summary.accepted += 1
    return summary
