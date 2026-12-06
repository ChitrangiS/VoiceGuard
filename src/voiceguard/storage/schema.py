"""Database schema (SQLAlchemy Core).

Integrity is pushed into the database wherever it is cheap: CHECK constraints for
enums/ranges, foreign keys, a UNIQUE idempotency key, and triggers that make the audit
log append-only. Application code is the second line of defence, not the only one.
"""

from sqlalchemy import (
    DDL,
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    event,
)

from voiceguard.domain.enums import Category, Decision, Layer, ProcessingStatus, Severity

SCHEMA_VERSION = 2

metadata = MetaData()


def _in(column: str, values: list[str]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


_STATUSES = [s.value for s in ProcessingStatus]
_DECISIONS = [d.value for d in Decision]
_LAYERS = [x.value for x in Layer]
_CATEGORIES = [c.value for c in Category]
_SEVERITIES = [s.name for s in Severity]

schema_meta = Table(
    "schema_meta",
    metadata,
    Column("key", String, primary_key=True),
    Column("value", String, nullable=False),
)

# One row per received record. Doubles as the durable job queue (status + attempts),
# so crash recovery needs no extra infrastructure.
submissions = Table(
    "submissions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("idempotency_key", String, nullable=False, unique=True),
    # NULL for records too malformed to carry an id (they are still recorded as REJECTED).
    Column("external_conversation_id", String, nullable=True),
    Column("content_hash", String, nullable=False),
    Column("ruleset_version", String, nullable=False),
    Column("raw_payload", Text, nullable=False),
    Column("status", String, nullable=False),
    Column("attempts", Integer, nullable=False, server_default="0"),
    Column("duplicate_count", Integer, nullable=False, server_default="0"),
    Column("last_error", Text, nullable=True),
    # Set only while PROCESSING; compared against "now" to detect dead workers.
    Column("lease_expires_at", String, nullable=True),
    Column("created_at", String, nullable=False),
    Column("updated_at", String, nullable=False),
    CheckConstraint(_in("status", _STATUSES), name="ck_submissions_status"),
    CheckConstraint("attempts >= 0", name="ck_submissions_attempts"),
    CheckConstraint(
        "status != 'PROCESSING' OR lease_expires_at IS NOT NULL",
        name="ck_processing_requires_lease",
    ),
    Index("ix_submissions_status", "status"),
    Index("ix_submissions_external_id", "external_conversation_id"),
)

evaluations = Table(
    "evaluations",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    # UNIQUE: at most one evaluation per submission, even under concurrent workers.
    Column("submission_id", Integer, ForeignKey("submissions.id"), nullable=False, unique=True),
    Column("ruleset_version", String, nullable=False),
    Column("decision", String, nullable=False),
    Column("risk_score", Float, nullable=False),
    Column("severity", String, nullable=True),
    Column("confidence", Float, nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("created_at", String, nullable=False),
    CheckConstraint(_in("decision", _DECISIONS), name="ck_evaluations_decision"),
    CheckConstraint("risk_score >= 0 AND risk_score <= 1", name="ck_evaluations_risk"),
    CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_evaluations_conf"),
    CheckConstraint("latency_ms >= 0", name="ck_evaluations_latency"),
    CheckConstraint(
        "severity IS NULL OR " + _in("severity", _SEVERITIES), name="ck_evaluations_severity"
    ),
    Index("ix_evaluations_decision", "decision"),
)

violations = Table(
    "violations",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("evaluation_id", Integer, ForeignKey("evaluations.id"), nullable=False),
    Column("rule_id", String, nullable=False),
    Column("category", String, nullable=False),
    Column("severity", String, nullable=False),
    Column("confidence", Float, nullable=False),
    Column("layer", String, nullable=False),
    Column("is_mandatory", Boolean, nullable=False),
    Column("explanation", Text, nullable=False),
    CheckConstraint(_in("category", _CATEGORIES), name="ck_violations_category"),
    CheckConstraint(_in("severity", _SEVERITIES), name="ck_violations_severity"),
    CheckConstraint(_in("layer", _LAYERS), name="ck_violations_layer"),
    CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_violations_conf"),
    Index("ix_violations_evaluation", "evaluation_id"),
)

evidence = Table(
    "evidence",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("violation_id", Integer, ForeignKey("violations.id"), nullable=False),
    Column("turn_index", Integer, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("snippet", Text, nullable=False),
    CheckConstraint("char_start >= 0 AND char_end > char_start", name="ck_evidence_span"),
    Index("ix_evidence_violation", "violation_id"),
)

# Append-only, hash-chained: each entry commits to the previous entry's hash.
audit_log = Table(
    "audit_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("submission_id", Integer, ForeignKey("submissions.id"), nullable=False),
    Column("event_type", String, nullable=False),
    Column("payload", Text, nullable=False),
    Column("prev_hash", String, nullable=False),
    Column("entry_hash", String, nullable=False, unique=True),
    Column("created_at", String, nullable=False),
    Index("ix_audit_submission", "submission_id"),
)

for _op in ("UPDATE", "DELETE"):
    event.listen(
        audit_log,
        "after_create",
        DDL(  # type: ignore[no-untyped-call]
            f"CREATE TRIGGER IF NOT EXISTS audit_log_no_{_op.lower()} "
            f"BEFORE {_op} ON audit_log "
            "BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END"
        ),
    )
