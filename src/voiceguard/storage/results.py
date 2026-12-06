"""Persisting evaluation outcomes. Callers wrap each call in a SAVEPOINT."""

import json

from sqlalchemy import Connection, insert

from voiceguard.domain.enums import Decision, ProcessingStatus
from voiceguard.domain.models import Verdict
from voiceguard.storage.audit import append_audit
from voiceguard.storage.repositories import ClaimedSubmission, transition_status
from voiceguard.storage.schema import evaluations, evidence, violations
from voiceguard.timeutil import utc_now_iso


def record_evaluation(
    conn: Connection, claimed: ClaimedSubmission, verdict: Verdict, latency_ms: float
) -> ProcessingStatus:
    """Store a verdict and move the job to its terminal status in one go.

    The fenced status transition runs first, so a worker that lost its lease fails here
    (StaleStateError) before writing anything. evaluations.submission_id is UNIQUE as a
    second guard against double evaluation.
    """
    final = (
        ProcessingStatus.NEEDS_REVIEW
        if verdict.decision == Decision.NEEDS_REVIEW
        else ProcessingStatus.PROCESSED
    )
    transition_status(
        conn,
        claimed.submission_id,
        expected=ProcessingStatus.PROCESSING,
        new=final,
        claim_token=claimed.attempt,
    )
    result = conn.execute(
        insert(evaluations).values(
            submission_id=claimed.submission_id,
            ruleset_version=verdict.ruleset_version,
            decision=verdict.decision.value,
            risk_score=verdict.risk_score,
            severity=verdict.severity.name if verdict.severity else None,
            confidence=verdict.confidence,
            latency_ms=latency_ms,
            created_at=utc_now_iso(),
        )
    )
    evaluation_id = int(result.inserted_primary_key[0])  # type: ignore[index]
    for finding in verdict.findings:
        v = conn.execute(
            insert(violations).values(
                evaluation_id=evaluation_id,
                rule_id=finding.rule_id,
                category=finding.category.value,
                severity=finding.severity.name,
                confidence=finding.confidence,
                layer=finding.layer.value,
                is_mandatory=finding.is_mandatory,
                explanation=finding.explanation,
            )
        )
        violation_id = int(v.inserted_primary_key[0])  # type: ignore[index]
        for ev in finding.evidence:
            conn.execute(
                insert(evidence).values(
                    violation_id=violation_id,
                    turn_index=ev.turn_index,
                    char_start=ev.char_start,
                    char_end=ev.char_end,
                    snippet=ev.snippet,
                )
            )
    append_audit(
        conn,
        claimed.submission_id,
        "EVALUATED",
        {
            "decision": verdict.decision.value,
            "risk_score": verdict.risk_score,
            "findings": json.dumps([f.rule_id for f in verdict.findings]),
        },
    )
    return final


def record_failure(
    conn: Connection,
    claimed: ClaimedSubmission,
    *,
    error: str,
    retryable: bool,
    max_attempts: int,
) -> ProcessingStatus:
    """Record a processing failure: retry while attempts remain, else FAILED."""
    retry = retryable and claimed.attempt < max_attempts
    new = ProcessingStatus.PENDING if retry else ProcessingStatus.FAILED
    transition_status(
        conn,
        claimed.submission_id,
        expected=ProcessingStatus.PROCESSING,
        new=new,
        error=error[:2000],
        claim_token=claimed.attempt,
    )
    return new
