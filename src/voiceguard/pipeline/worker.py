"""Batch worker: claim -> evaluate (outside any transaction) -> persist.

Guarantees (each backed by a test):
* No exception from an evaluator or a malformed stored payload escapes: it becomes a
  recorded retry or FAILED status.
* Evaluation happens outside DB transactions, so slow work never holds the write lock.
* A worker that outlives its lease cannot overwrite a newer claimant (fencing token).
* Dead workers are recovered via lease expiry, bounded by max_attempts.
"""

import time
from dataclasses import dataclass

from pydantic import ValidationError
from sqlalchemy import Connection, Engine
from sqlalchemy.exc import IntegrityError

from voiceguard.config import Settings
from voiceguard.domain.enums import ProcessingStatus
from voiceguard.domain.models import Conversation, Verdict
from voiceguard.domain.validation import validate_verdict_against_conversation
from voiceguard.errors import StaleStateError, TransientError
from voiceguard.logging_setup import get_logger
from voiceguard.pipeline.evaluator import Evaluator
from voiceguard.storage.repositories import (
    ClaimedSubmission,
    claim_pending,
    requeue_expired,
)
from voiceguard.storage.results import record_evaluation, record_failure

log = get_logger("worker")


@dataclass
class ProcessSummary:
    processed: int = 0
    needs_review: int = 0
    failed: int = 0
    retried: int = 0
    lost_claims: int = 0
    recovered_requeued: int = 0
    recovered_failed: int = 0

    def merge(self, other: "ProcessSummary") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass(frozen=True)
class _Success:
    verdict: Verdict
    latency_ms: float


@dataclass(frozen=True)
class _Failure:
    error: str
    retryable: bool


def _evaluate_one(claimed: ClaimedSubmission, evaluator: Evaluator) -> _Success | _Failure:
    try:
        conversation = Conversation.model_validate_json(claimed.raw_payload)
    except ValidationError as exc:
        return _Failure(
            f"stored payload is not a valid conversation: {exc.error_count()} errors", False
        )
    started = time.perf_counter()
    try:
        verdict = evaluator.evaluate(conversation)
        validate_verdict_against_conversation(
            verdict, conversation, ruleset_version=claimed.ruleset_version
        )
    except TransientError as exc:
        return _Failure(f"transient: {exc}", True)
    except Exception as exc:  # any evaluator bug is recorded, never propagated
        log.exception("evaluation failed", extra={"submission_id": claimed.submission_id})
        return _Failure(f"{type(exc).__name__}: {exc}", False)
    return _Success(verdict, (time.perf_counter() - started) * 1000)


def process_pending(
    engine: Engine, evaluator: Evaluator, settings: Settings, *, max_batches: int | None = None
) -> ProcessSummary:
    summary = ProcessSummary()
    batches = 0
    while max_batches is None or batches < max_batches:
        with engine.begin() as conn:
            requeued, failed = requeue_expired(conn, max_attempts=settings.max_attempts)
            claimed = claim_pending(
                conn,
                ruleset_version=evaluator.ruleset_version,
                limit=settings.batch_size,
                lease_seconds=settings.lease_seconds,
            )
        summary.recovered_requeued += requeued
        summary.recovered_failed += failed
        if not claimed:
            break
        batches += 1
        outcomes = [(c, _evaluate_one(c, evaluator)) for c in claimed]
        with engine.begin() as conn:
            for claim, outcome in outcomes:
                _persist(conn, claim, outcome, settings, summary)
    return summary


def _persist(
    conn: Connection,
    claim: ClaimedSubmission,
    outcome: _Success | _Failure,
    settings: Settings,
    summary: ProcessSummary,
) -> None:
    try:
        # SAVEPOINT: losing a claim or hitting a constraint must not poison the batch.
        with conn.begin_nested():
            if isinstance(outcome, _Success):
                status = record_evaluation(conn, claim, outcome.verdict, outcome.latency_ms)
            else:
                status = record_failure(
                    conn,
                    claim,
                    error=outcome.error,
                    retryable=outcome.retryable,
                    max_attempts=settings.max_attempts,
                )
    except (StaleStateError, IntegrityError):
        summary.lost_claims += 1
        log.warning("claim lost; result discarded", extra={"submission_id": claim.submission_id})
        return
    if status == ProcessingStatus.PROCESSED:
        summary.processed += 1
    elif status == ProcessingStatus.NEEDS_REVIEW:
        summary.needs_review += 1
    elif status == ProcessingStatus.PENDING:
        summary.retried += 1
    else:
        summary.failed += 1
