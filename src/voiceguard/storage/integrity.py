"""Read-only consistency checks for persisted VoiceGuard records."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import ValidationError
from sqlalchemy import Connection, select, text

from voiceguard.domain.enums import ALLOWED_TRANSITIONS, Decision, ProcessingStatus, Severity
from voiceguard.domain.hashing import content_hash
from voiceguard.domain.models import Conversation
from voiceguard.storage.audit import ChainVerification, verify_chain
from voiceguard.storage.schema import audit_log, evaluations, evidence, submissions, violations


@dataclass(frozen=True)
class IntegrityIssue:
    check: str
    entity: str
    entity_id: int
    detail: str


@dataclass(frozen=True)
class IntegrityReport:
    audit_chain: ChainVerification
    issues: tuple[IntegrityIssue, ...]

    @property
    def ok(self) -> bool:
        return self.audit_chain.ok and not self.issues


def verify_integrity(conn: Connection) -> IntegrityReport:
    """Check audit, state/result relationships, foreign keys, payloads and evidence.

    This function is deliberately read-only: it reports corruption and never repairs it.
    """
    issues: list[IntegrityIssue] = []
    chain = verify_chain(conn)
    if not chain.ok:
        issues.append(
            IntegrityIssue(
                "audit_chain",
                "audit_log",
                chain.first_bad_id or 0,
                "audit hash chain verification failed",
            )
        )

    audited_status: dict[int, ProcessingStatus] = {}
    receipt_counts: dict[int, int] = {}
    for audit_row in conn.execute(
        select(
            audit_log.c.id, audit_log.c.submission_id, audit_log.c.event_type, audit_log.c.payload
        ).order_by(audit_log.c.id)
    ):
        try:
            payload = json.loads(audit_row.payload)
        except (TypeError, ValueError):
            issues.append(
                IntegrityIssue("audit_payload_invalid", "audit_log", audit_row.id, "invalid JSON")
            )
            continue
        if not isinstance(payload, dict):
            issues.append(
                IntegrityIssue(
                    "audit_payload_invalid", "audit_log", audit_row.id, "payload is not an object"
                )
            )
            continue
        if audit_row.event_type == "SUBMISSION_RECEIVED":
            receipt_counts[audit_row.submission_id] = (
                receipt_counts.get(audit_row.submission_id, 0) + 1
            )
            if receipt_counts[audit_row.submission_id] > 1:
                issues.append(
                    IntegrityIssue(
                        "duplicate_submission_receipt",
                        "audit_log",
                        audit_row.id,
                        "submission has multiple receipt events",
                    )
                )
            try:
                audited_status[audit_row.submission_id] = ProcessingStatus(payload["status"])
            except (KeyError, ValueError):
                issues.append(
                    IntegrityIssue(
                        "audit_payload_invalid",
                        "audit_log",
                        audit_row.id,
                        "receipt has an invalid initial status",
                    )
                )
        elif audit_row.event_type == "STATUS_CHANGED":
            try:
                old = ProcessingStatus(payload["from"])
                new = ProcessingStatus(payload["to"])
            except (KeyError, ValueError):
                issues.append(
                    IntegrityIssue(
                        "audit_payload_invalid",
                        "audit_log",
                        audit_row.id,
                        "status event has an invalid transition",
                    )
                )
                continue
            current = audited_status.get(audit_row.submission_id)
            if current != old:
                issues.append(
                    IntegrityIssue(
                        "audit_transition_mismatch",
                        "audit_log",
                        audit_row.id,
                        "transition source differs from prior audited state",
                    )
                )
            if new not in ALLOWED_TRANSITIONS[old]:
                issues.append(
                    IntegrityIssue(
                        "audit_transition_invalid",
                        "audit_log",
                        audit_row.id,
                        f"{old.value} -> {new.value} is not allowed",
                    )
                )
            audited_status[audit_row.submission_id] = new

    for table, row_id, parent, _fk in conn.execute(text("PRAGMA foreign_key_check")):
        issues.append(
            IntegrityIssue(
                "foreign_key",
                str(table),
                int(row_id or 0),
                f"references missing row in {parent}",
            )
        )

    submission_rows = conn.execute(
        select(
            submissions.c.id,
            submissions.c.external_conversation_id,
            submissions.c.content_hash,
            submissions.c.raw_payload,
            submissions.c.status,
            submissions.c.ruleset_version,
            submissions.c.lease_expires_at,
        )
    ).all()
    evaluation_rows = conn.execute(
        select(
            evaluations.c.id,
            evaluations.c.submission_id,
            evaluations.c.ruleset_version,
            evaluations.c.decision,
            evaluations.c.severity,
            submissions.c.id.label("joined_submission_id"),
        ).select_from(
            evaluations.outerjoin(submissions, evaluations.c.submission_id == submissions.c.id)
        )
    ).all()
    by_submission = {row.submission_id: row for row in evaluation_rows}
    findings_by_evaluation: dict[int, list[str]] = {}
    for evaluation_id, severity in conn.execute(
        select(violations.c.evaluation_id, violations.c.severity)
    ):
        findings_by_evaluation.setdefault(evaluation_id, []).append(severity)

    for evaluation_row in evaluation_rows:
        if evaluation_row.joined_submission_id is None:
            issues.append(
                IntegrityIssue(
                    "orphan_evaluation",
                    "evaluations",
                    evaluation_row.id,
                    "submission does not exist",
                )
            )

    conversations: dict[int, Conversation | None] = {}
    for submission_row in submission_rows:
        sid = submission_row.id
        try:
            status = ProcessingStatus(submission_row.status)
        except ValueError:
            issues.append(
                IntegrityIssue("invalid_status", "submissions", sid, "unknown processing status")
            )
            continue
        if receipt_counts.get(sid, 0) == 0:
            issues.append(
                IntegrityIssue(
                    "missing_submission_audit", "submissions", sid, "no receipt event exists"
                )
            )
        elif audited_status.get(sid) != status:
            issues.append(
                IntegrityIssue(
                    "audit_state_mismatch",
                    "submissions",
                    sid,
                    "stored status differs from the final audited status",
                )
            )
        evaluation = by_submission.get(sid)
        if (
            status in (ProcessingStatus.PROCESSED, ProcessingStatus.NEEDS_REVIEW)
            and evaluation is None
        ):
            issues.append(
                IntegrityIssue(
                    "missing_evaluation",
                    "submissions",
                    sid,
                    f"{status.value} row has no evaluation",
                )
            )
        if evaluation is not None:
            if status not in (ProcessingStatus.PROCESSED, ProcessingStatus.NEEDS_REVIEW):
                issues.append(
                    IntegrityIssue(
                        "unexpected_evaluation",
                        "submissions",
                        sid,
                        f"{status.value} row has an evaluation",
                    )
                )
            if evaluation.ruleset_version != submission_row.ruleset_version:
                issues.append(
                    IntegrityIssue(
                        "ruleset_mismatch",
                        "evaluations",
                        evaluation.id,
                        "ruleset differs from submission",
                    )
                )
            if (status == ProcessingStatus.NEEDS_REVIEW) != (
                evaluation.decision == Decision.NEEDS_REVIEW.value
            ):
                issues.append(
                    IntegrityIssue(
                        "decision_status_mismatch",
                        "evaluations",
                        evaluation.id,
                        f"{evaluation.decision} is inconsistent with {status.value}",
                    )
                )
            findings = findings_by_evaluation.get(evaluation.id, [])
            if (evaluation.decision == Decision.COMPLIANT.value and findings) or (
                evaluation.decision == Decision.VIOLATION.value and not findings
            ):
                issues.append(
                    IntegrityIssue(
                        "decision_findings_mismatch",
                        "evaluations",
                        evaluation.id,
                        f"{evaluation.decision} is inconsistent with its violation rows",
                    )
                )
            try:
                expected_severity = max((Severity[name] for name in findings), default=None)
            except KeyError:
                expected_severity = None
                issues.append(
                    IntegrityIssue(
                        "invalid_finding_severity",
                        "evaluations",
                        evaluation.id,
                        "violation contains an unknown severity",
                    )
                )
            expected_severity_name = expected_severity.name if expected_severity else None
            if evaluation.severity != expected_severity_name:
                issues.append(
                    IntegrityIssue(
                        "severity_mismatch",
                        "evaluations",
                        evaluation.id,
                        "evaluation severity differs from its violation rows",
                    )
                )
        lease_present = submission_row.lease_expires_at is not None
        if (status == ProcessingStatus.PROCESSING) != lease_present:
            issues.append(
                IntegrityIssue(
                    "lease_status_mismatch",
                    "submissions",
                    sid,
                    "PROCESSING requires a lease and other states must not retain one",
                )
            )
        if status == ProcessingStatus.PROCESSING and submission_row.lease_expires_at is not None:
            try:
                lease = datetime.fromisoformat(submission_row.lease_expires_at)
                valid_lease = (
                    lease.tzinfo is not None
                    and lease.utcoffset() == UTC.utcoffset(lease)
                    and lease.isoformat(timespec="microseconds") == submission_row.lease_expires_at
                )
            except ValueError:
                valid_lease = False
            if not valid_lease:
                issues.append(
                    IntegrityIssue(
                        "invalid_lease", "submissions", sid, "lease is not canonical UTC ISO-8601"
                    )
                )

        if submission_row.external_conversation_id is None:
            conversations[sid] = None
            continue
        try:
            conversation = Conversation.model_validate_json(submission_row.raw_payload)
        except (ValidationError, ValueError):
            conversation = None
            issues.append(
                IntegrityIssue(
                    "invalid_payload", "submissions", sid, "stored conversation is invalid"
                )
            )
        conversations[sid] = conversation
        if conversation is not None:
            if conversation.conversation_id != submission_row.external_conversation_id:
                issues.append(
                    IntegrityIssue(
                        "conversation_id_mismatch",
                        "submissions",
                        sid,
                        "payload conversation ID differs from stored external ID",
                    )
                )
            if content_hash(conversation) != submission_row.content_hash:
                issues.append(
                    IntegrityIssue(
                        "content_hash_mismatch",
                        "submissions",
                        sid,
                        "payload hash differs from stored hash",
                    )
                )

    violation_evidence = conn.execute(
        select(
            violations.c.id,
            evaluations.c.submission_id,
            evidence.c.id.label("evidence_id"),
            evidence.c.turn_index,
            evidence.c.char_start,
            evidence.c.char_end,
            evidence.c.snippet,
        ).select_from(
            violations.join(evaluations, violations.c.evaluation_id == evaluations.c.id).outerjoin(
                evidence, evidence.c.violation_id == violations.c.id
            )
        )
    ).all()
    evidence_counts: dict[int, int] = {}
    for evidence_row in violation_evidence:
        evidence_counts[evidence_row.id] = evidence_counts.get(evidence_row.id, 0) + int(
            evidence_row.evidence_id is not None
        )
        if evidence_row.evidence_id is None:
            continue
        conversation = conversations.get(evidence_row.submission_id)
        if conversation is None:
            issues.append(
                IntegrityIssue(
                    "evidence_without_conversation",
                    "evidence",
                    evidence_row.evidence_id,
                    "evidence cannot be checked against a valid stored conversation",
                )
            )
            continue
        if evidence_row.turn_index < 0 or evidence_row.turn_index >= len(conversation.turns):
            valid = False
        else:
            turn_text = conversation.turns[evidence_row.turn_index].text
            valid = (
                evidence_row.char_end <= len(turn_text)
                and turn_text[evidence_row.char_start : evidence_row.char_end]
                == evidence_row.snippet
            )
        if not valid:
            issues.append(
                IntegrityIssue(
                    "evidence_mismatch",
                    "evidence",
                    evidence_row.evidence_id,
                    "span does not match transcript text",
                )
            )
    for violation_id, count in evidence_counts.items():
        if count == 0:
            issues.append(
                IntegrityIssue(
                    "missing_evidence", "violations", violation_id, "violation has no evidence"
                )
            )

    return IntegrityReport(chain, tuple(issues))
