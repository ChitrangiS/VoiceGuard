"""Submission persistence: idempotent enqueue and state-machine transitions.

All functions take a Connection and never commit: the caller owns the transaction, so a
state change and its audit entry always commit (or roll back) together.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Connection, insert, select, update
from sqlalchemy.exc import IntegrityError

from voiceguard.domain.enums import ALLOWED_TRANSITIONS, ProcessingStatus
from voiceguard.errors import InvalidTransitionError, InvariantViolationError, StaleStateError
from voiceguard.storage.audit import append_audit
from voiceguard.storage.schema import submissions
from voiceguard.timeutil import utc_iso_in, utc_now_iso


@dataclass(frozen=True)
class EnqueueResult:
    submission_id: int
    created: bool


def enqueue_submission(
    conn: Connection,
    *,
    idempotency_key: str,
    external_conversation_id: str | None,
    content_hash: str,
    ruleset_version: str,
    raw_payload: str,
    initial_status: ProcessingStatus = ProcessingStatus.PENDING,
    reason: str | None = None,
) -> EnqueueResult:
    """Insert once per idempotency key. A duplicate returns the existing row id.

    Duplicates bump duplicate_count (observability) but create NO new audit entry:
    duplicate delivery must not multiply audit records.
    """
    if initial_status not in (ProcessingStatus.PENDING, ProcessingStatus.REJECTED):
        raise InvalidTransitionError(f"cannot enqueue with status {initial_status.value}")

    now = utc_now_iso()
    try:
        # SAVEPOINT so a unique-key collision does not poison the outer transaction.
        with conn.begin_nested():
            result = conn.execute(
                insert(submissions).values(
                    idempotency_key=idempotency_key,
                    external_conversation_id=external_conversation_id,
                    content_hash=content_hash,
                    ruleset_version=ruleset_version,
                    raw_payload=raw_payload,
                    status=initial_status.value,
                    last_error=reason,
                    created_at=now,
                    updated_at=now,
                )
            )
        pk = result.inserted_primary_key
        if pk is None:
            raise InvariantViolationError("submission insert returned no primary key")
        submission_id = int(pk[0])
    except IntegrityError:
        existing = conn.execute(
            select(submissions.c.id).where(submissions.c.idempotency_key == idempotency_key)
        ).scalar_one()
        conn.execute(
            update(submissions)
            .where(submissions.c.id == existing)
            .values(duplicate_count=submissions.c.duplicate_count + 1)
        )
        return EnqueueResult(submission_id=int(existing), created=False)

    append_audit(
        conn,
        submission_id,
        "SUBMISSION_RECEIVED",
        {"status": initial_status.value, "ruleset_version": ruleset_version, "reason": reason},
    )
    return EnqueueResult(submission_id=submission_id, created=True)


def transition_status(
    conn: Connection,
    submission_id: int,
    *,
    expected: ProcessingStatus,
    new: ProcessingStatus,
    error: str | None = None,
    lease_expires_at: str | None = None,
    claim_token: int | None = None,
) -> None:
    """Move a submission along the state machine using optimistic concurrency.

    The UPDATE is conditional on the current status, so two workers racing for the same
    row cannot both win: the loser gets StaleStateError and must not proceed.

    claim_token is a fencing token (the attempt number the caller was given when it
    claimed the job). If the lease expired and another worker re-claimed the job, the
    attempt number moved on and the original worker's late write is refused.
    """
    if new not in ALLOWED_TRANSITIONS[expected]:
        raise InvalidTransitionError(f"{expected.value} -> {new.value} is not allowed")

    if new == ProcessingStatus.PROCESSING:
        if lease_expires_at is None:
            raise InvalidTransitionError(
                "entering PROCESSING requires a future UTC lease expiration"
            )
        try:
            parsed_lease = datetime.fromisoformat(lease_expires_at)
        except ValueError as exc:
            raise InvalidTransitionError("lease expiration must be canonical UTC ISO-8601") from exc
        if parsed_lease.tzinfo is None or parsed_lease.utcoffset() != UTC.utcoffset(parsed_lease):
            raise InvalidTransitionError("lease expiration must be canonical UTC ISO-8601")
        if parsed_lease.isoformat(timespec="microseconds") != lease_expires_at:
            raise InvalidTransitionError("lease expiration must be canonical UTC ISO-8601")
        if parsed_lease <= datetime.now(UTC):
            raise InvalidTransitionError("entering PROCESSING requires a future lease expiration")

    values: dict[str, object] = {
        "status": new.value,
        "updated_at": utc_now_iso(),
        "last_error": error,
        "lease_expires_at": lease_expires_at,
    }
    if new == ProcessingStatus.PROCESSING:
        values["attempts"] = submissions.c.attempts + 1

    conditions = [submissions.c.id == submission_id, submissions.c.status == expected.value]
    if claim_token is not None:
        conditions.append(submissions.c.attempts == claim_token)
    result = conn.execute(update(submissions).where(*conditions).values(**values))
    if result.rowcount != 1:
        raise StaleStateError(
            f"submission {submission_id} was not in status {expected.value} (changed concurrently)"
        )
    append_audit(
        conn,
        submission_id,
        "STATUS_CHANGED",
        {"from": expected.value, "to": new.value, "error": error},
    )


def get_status(conn: Connection, submission_id: int) -> ProcessingStatus | None:
    value = conn.execute(
        select(submissions.c.status).where(submissions.c.id == submission_id)
    ).scalar_one_or_none()
    return ProcessingStatus(value) if value is not None else None


@dataclass(frozen=True)
class ClaimedSubmission:
    submission_id: int
    external_conversation_id: str | None
    raw_payload: str
    ruleset_version: str
    attempt: int  # fencing token: must be presented when recording the outcome


def claim_pending(
    conn: Connection, *, ruleset_version: str, limit: int, lease_seconds: int
) -> list[ClaimedSubmission]:
    """Atomically move up to `limit` PENDING jobs to PROCESSING with a lease.

    Only jobs for the evaluator's own ruleset are claimed, so a verdict is never produced
    under a different ruleset than the one the submission was recorded against.
    """
    rows = conn.execute(
        select(
            submissions.c.id,
            submissions.c.external_conversation_id,
            submissions.c.raw_payload,
            submissions.c.ruleset_version,
            submissions.c.attempts,
        )
        .where(
            submissions.c.status == ProcessingStatus.PENDING.value,
            submissions.c.ruleset_version == ruleset_version,
        )
        .order_by(submissions.c.id)
        .limit(limit)
    ).all()
    claimed: list[ClaimedSubmission] = []
    lease = utc_iso_in(lease_seconds)
    for row in rows:
        transition_status(
            conn,
            row.id,
            expected=ProcessingStatus.PENDING,
            new=ProcessingStatus.PROCESSING,
            lease_expires_at=lease,
        )
        claimed.append(
            ClaimedSubmission(
                submission_id=row.id,
                external_conversation_id=row.external_conversation_id,
                raw_payload=row.raw_payload,
                ruleset_version=row.ruleset_version,
                attempt=row.attempts + 1,
            )
        )
    return claimed


def requeue_expired(conn: Connection, *, max_attempts: int) -> tuple[int, int]:
    """Recover jobs whose worker died. Returns (requeued, failed).

    A job past its lease goes back to PENDING, or to FAILED once it has used all its
    attempts (a job that keeps killing workers must not loop forever).
    """
    expired = conn.execute(
        select(submissions.c.id, submissions.c.attempts).where(
            submissions.c.status == ProcessingStatus.PROCESSING.value,
            submissions.c.lease_expires_at < utc_now_iso(),
        )
    ).all()
    requeued = failed = 0
    for row in expired:
        exhausted = row.attempts >= max_attempts
        try:
            transition_status(
                conn,
                row.id,
                expected=ProcessingStatus.PROCESSING,
                new=ProcessingStatus.FAILED if exhausted else ProcessingStatus.PENDING,
                error="lease expired; attempts exhausted" if exhausted else "lease expired",
            )
        except StaleStateError:
            continue  # the worker finished just now; nothing to recover
        if exhausted:
            failed += 1
        else:
            requeued += 1
    return requeued, failed
