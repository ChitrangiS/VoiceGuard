from sqlalchemy import insert, select, update
from tests.helpers import enqueue, make_conversation
from tests.stubs import StubEvaluator, compliant, violating

from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.integrity import verify_integrity
from voiceguard.storage.schema import evaluations, evidence, submissions, violations


def test_intact_database_passes_integrity_check(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(c, r)), settings)
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert report.ok and report.issues == ()


def test_terminal_submission_without_evaluation_is_reported(engine) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
        conn.execute(
            update(submissions)
            .where(submissions.c.id == result.submission_id)
            .values(status="PROCESSED")
        )
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "missing_evaluation" for issue in report.issues)


def test_unlogged_submission_state_change_is_reported(engine) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
        conn.execute(
            update(submissions)
            .where(submissions.c.id == result.submission_id)
            .values(status="FAILED")
        )
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(
        issue.check == "audit_state_mismatch" and issue.entity_id == result.submission_id
        for issue in report.issues
    )


def test_pending_submission_with_evaluation_is_reported(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(c, r)), settings)
    with engine.begin() as conn:
        conn.execute(
            update(submissions)
            .where(submissions.c.id == result.submission_id)
            .values(status="PENDING")
        )
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "unexpected_evaluation" for issue in report.issues)


def test_corrupted_evidence_span_is_reported(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: violating(c, r)), settings)
    with engine.begin() as conn:
        conn.execute(update(evidence).values(snippet="forged"))
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "evidence_mismatch" for issue in report.issues)


def test_negative_evidence_turn_index_is_reported(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: violating(c, r)), settings)
    with engine.begin() as conn:
        conn.execute(update(evidence).values(turn_index=-1))
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "evidence_mismatch" for issue in report.issues)


def test_orphan_database_row_is_reported(engine) -> None:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        raw = conn.connection.driver_connection
        raw.execute("PRAGMA foreign_keys=OFF")
        raw.execute(
            "INSERT INTO evidence (violation_id, turn_index, char_start, char_end, snippet) "
            "VALUES (999, 0, 0, 1, 'x')"
        )
        raw.execute("PRAGMA foreign_keys=ON")
        report = verify_integrity(conn)
    assert any(
        issue.check == "foreign_key" and issue.entity == "evidence" for issue in report.issues
    )


def test_checker_reports_corrupted_stored_conversation(engine) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
        conn.execute(
            update(submissions)
            .where(submissions.c.id == result.submission_id)
            .values(raw_payload="not-json")
        )
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "invalid_payload" for issue in report.issues)


def test_checker_reports_invalid_processing_lease(engine) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
    with engine.connect() as conn:
        raw = conn.connection.driver_connection
        raw.execute("DROP TRIGGER submissions_processing_lease_update")
        raw.execute(
            "UPDATE submissions SET status='PROCESSING', lease_expires_at='not-a-date' WHERE id=?",
            (result.submission_id,),
        )
        report = verify_integrity(conn)
    assert any(issue.check == "invalid_lease" for issue in report.issues)


def test_checker_reports_decision_findings_mismatch(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        result = enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(c, r)), settings)
    with engine.begin() as conn:
        evaluation_id = conn.execute(select(evaluations.c.id)).scalar_one()
        violation_id = conn.execute(
            insert(violations)
            .values(
                evaluation_id=evaluation_id,
                rule_id="CORRUPTION",
                category="SENSITIVE_DATA_EXPOSURE",
                severity="HIGH",
                confidence=1.0,
                layer="DETERMINISTIC",
                is_mandatory=True,
                explanation="corrupted row",
            )
            .returning(violations.c.id)
        ).scalar_one()
        conn.execute(
            insert(evidence).values(
                violation_id=violation_id,
                turn_index=0,
                char_start=0,
                char_end=5,
                snippet="hello",
            )
        )
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(
        issue.check == "decision_findings_mismatch" and issue.entity_id == evaluation_id
        for issue in report.issues
    )
    assert result.submission_id > 0


def test_checker_reports_evaluation_severity_mismatch(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        enqueue(conn, make_conversation())
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: violating(c, r)), settings)
    with engine.begin() as conn:
        conn.execute(update(evaluations).values(severity="LOW"))
    with engine.connect() as conn:
        report = verify_integrity(conn)
    assert any(issue.check == "severity_mismatch" for issue in report.issues)
