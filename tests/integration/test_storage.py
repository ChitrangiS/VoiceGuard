import sqlite3

import pytest
from sqlalchemy import Engine, event, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from tests.helpers import enqueue, make_conversation

from voiceguard.config import Settings
from voiceguard.domain.enums import ALLOWED_TRANSITIONS, ProcessingStatus
from voiceguard.errors import InvalidTransitionError, StaleStateError
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.db import create_db_engine, get_schema_version, init_db
from voiceguard.storage.repositories import get_status, transition_status
from voiceguard.storage.schema import (
    SCHEMA_VERSION,
    audit_log,
    evaluations,
    evidence,
    submissions,
)
from voiceguard.timeutil import utc_iso_in

S = ProcessingStatus


def _count(conn, table) -> int:  # type: ignore[no-untyped-def]
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_init_db_is_idempotent(engine: Engine) -> None:
    init_db(engine)
    init_db(engine)
    assert get_schema_version(engine) == SCHEMA_VERSION


def test_v1_schema_migrates_lease_enforcement_without_recreating_data(tmp_path) -> None:  # type: ignore[no-untyped-def]
    legacy_engine, sid = _make_v1_database(f"sqlite:///{tmp_path / 'legacy.db'}")
    try:
        init_db(legacy_engine)
        assert get_schema_version(legacy_engine) == SCHEMA_VERSION
        with legacy_engine.connect() as conn:
            assert conn.execute(select(submissions.c.id)).scalar_one() == sid
        with pytest.raises(IntegrityError), legacy_engine.begin() as conn:
            conn.execute(
                update(submissions).where(submissions.c.id == sid).values(status="PROCESSING")
            )
        init_db(legacy_engine)  # repeated migration is idempotent
        assert get_schema_version(legacy_engine) == SCHEMA_VERSION
    finally:
        legacy_engine.dispose()


def _make_v1_database(database_url: str | None):
    assert database_url is not None
    path = database_url.removeprefix("sqlite:///")
    with sqlite3.connect(path) as raw:
        raw.executescript(
            """
            CREATE TABLE schema_meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL);
            INSERT INTO schema_meta VALUES ('schema_version', '1');
            CREATE TABLE submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key VARCHAR NOT NULL UNIQUE,
                external_conversation_id VARCHAR,
                content_hash VARCHAR NOT NULL,
                ruleset_version VARCHAR NOT NULL,
                raw_payload TEXT NOT NULL,
                status VARCHAR NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                lease_expires_at VARCHAR,
                created_at VARCHAR NOT NULL,
                updated_at VARCHAR NOT NULL,
                CHECK (status IN ('PENDING','PROCESSING','PROCESSED','NEEDS_REVIEW','REJECTED','FAILED')),
                CHECK (attempts >= 0)
            );
            INSERT INTO submissions (
                idempotency_key, external_conversation_id, content_hash, ruleset_version,
                raw_payload, status, created_at, updated_at
            ) VALUES ('legacy-key', 'legacy-id', 'digest', '0.1.0',
                '{"conversation_id":"legacy-id","turns":[{"index":0,"role":"agent","text":"hi"}]}',
                'PENDING', '2026-01-01T00:00:00.000000+00:00',
                '2026-01-01T00:00:00.000000+00:00');
            """
        )
    legacy_settings = Settings(database_url=database_url)
    legacy_engine = create_db_engine(legacy_settings)
    return legacy_engine, 1


def test_failed_v1_migration_rolls_back_triggers_and_version(tmp_path) -> None:  # type: ignore[no-untyped-def]
    database_url = f"sqlite:///{tmp_path / 'legacy.db'}"
    legacy_engine, sid = _make_v1_database(database_url)

    def fail_on_second_trigger(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        if "CREATE TRIGGER IF NOT EXISTS submissions_processing_lease_update" in statement:
            raise RuntimeError("injected migration failure")

    event.listen(legacy_engine, "before_cursor_execute", fail_on_second_trigger)
    try:
        with pytest.raises(RuntimeError, match="injected migration failure"):
            init_db(legacy_engine)
    finally:
        event.remove(legacy_engine, "before_cursor_execute", fail_on_second_trigger)

    assert get_schema_version(legacy_engine) == 1
    with legacy_engine.connect() as conn:
        assert conn.execute(select(submissions.c.id)).scalar_one() == sid
        trigger_count = conn.execute(
            text(
                "SELECT count(*) FROM sqlite_master WHERE type='trigger' "
                "AND name IN ('submissions_processing_lease_insert', "
                "'submissions_processing_lease_update')"
            )
        ).scalar_one()
        assert trigger_count == 0
    try:
        init_db(legacy_engine)
        assert get_schema_version(legacy_engine) == SCHEMA_VERSION
    finally:
        legacy_engine.dispose()


def test_database_rejects_processing_without_a_future_lease(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
    for lease in (
        None,
        "not-a-date",
        "2000-01-01T00:00:00.000000+00:00",
        "2999-01-01T00:00:00.000000+01:00",
    ):
        with pytest.raises(IntegrityError), engine.begin() as conn:
            conn.execute(
                update(submissions)
                .where(submissions.c.id == sid)
                .values(status="PROCESSING", lease_expires_at=lease)
            )
    with engine.begin() as conn:
        conn.execute(
            update(submissions)
            .where(submissions.c.id == sid)
            .values(status="PROCESSING", lease_expires_at=utc_iso_in(60))
        )


def test_enqueue_creates_pending_row_and_one_audit_entry(engine: Engine) -> None:
    with engine.begin() as conn:
        res = enqueue(conn, make_conversation())
        assert res.created
        assert get_status(conn, res.submission_id) == S.PENDING
        assert _count(conn, audit_log) == 1


def test_duplicate_enqueue_is_collapsed_without_new_audit_records(engine: Engine) -> None:
    """Invariant: duplicate submissions do not create duplicate audit records."""
    conv = make_conversation()
    with engine.begin() as conn:
        first = enqueue(conn, conv)
        second = enqueue(conn, conv)
        assert not second.created and second.submission_id == first.submission_id
        assert _count(conn, submissions) == 1
        assert _count(conn, audit_log) == 1
        dup = conn.execute(select(submissions.c.duplicate_count)).scalar_one()
        assert dup == 1


def test_new_ruleset_version_is_a_distinct_submission(engine: Engine) -> None:
    conv = make_conversation()
    with engine.begin() as conn:
        a = enqueue(conn, conv, ruleset="1")
        b = enqueue(conn, conv, ruleset="2")
        assert a.submission_id != b.submission_id


def test_rejected_record_without_id_is_still_recorded(engine: Engine) -> None:
    from voiceguard.domain.hashing import raw_content_hash, raw_idempotency_key
    from voiceguard.storage.repositories import enqueue_submission

    raw = '{"not": "a conversation"'
    digest = raw_content_hash(raw)
    with engine.begin() as conn:
        res = enqueue_submission(
            conn,
            idempotency_key=raw_idempotency_key(digest, "0.1.0"),
            external_conversation_id=None,
            content_hash=digest,
            ruleset_version="0.1.0",
            raw_payload=raw,
            initial_status=S.REJECTED,
        )
        assert get_status(conn, res.submission_id) == S.REJECTED


def test_cannot_enqueue_directly_into_processing(engine: Engine) -> None:
    with engine.begin() as conn, pytest.raises(InvalidTransitionError):
        enqueue(conn, make_conversation(), status=S.PROCESSING)


def test_happy_path_transitions_are_audited_and_count_attempts(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        transition_status(
            conn, sid, expected=S.PENDING, new=S.PROCESSING, lease_expires_at=utc_iso_in(60)
        )
        transition_status(conn, sid, expected=S.PROCESSING, new=S.PROCESSED)
        assert get_status(conn, sid) == S.PROCESSED
        assert conn.execute(select(submissions.c.attempts)).scalar_one() == 1
        assert _count(conn, audit_log) == 3  # received + 2 transitions


ILLEGAL = [(a, b) for a in S for b in S if b not in ALLOWED_TRANSITIONS[a]]


@pytest.mark.parametrize("current,new", ILLEGAL)
def test_every_illegal_transition_is_rejected(engine: Engine, current: S, new: S) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        with pytest.raises(InvalidTransitionError):
            transition_status(conn, sid, expected=current, new=new)


def test_stale_expected_status_is_detected(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        with pytest.raises(StaleStateError):
            # row is PENDING, caller wrongly believes it is PROCESSING
            transition_status(conn, sid, expected=S.PROCESSING, new=S.PROCESSED)


def test_entering_processing_requires_a_lease(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        with pytest.raises(InvalidTransitionError, match="requires a future UTC lease"):
            transition_status(conn, sid, expected=S.PENDING, new=S.PROCESSING)
        assert get_status(conn, sid) == S.PENDING
        assert _count(conn, audit_log) == 1


def test_processing_requires_a_future_canonical_utc_lease(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        for lease in ("not-a-date", "2000-01-01T00:00:00.000000+00:00"):
            with pytest.raises(InvalidTransitionError):
                transition_status(
                    conn,
                    sid,
                    expected=S.PENDING,
                    new=S.PROCESSING,
                    lease_expires_at=lease,
                )
        transition_status(
            conn, sid, expected=S.PENDING, new=S.PROCESSING, lease_expires_at=utc_iso_in(60)
        )
        assert get_status(conn, sid) == S.PROCESSING


def test_processing_lease_must_be_utc_canonical_for_safe_expiry_ordering(
    engine: Engine,
) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        with pytest.raises(InvalidTransitionError, match="canonical UTC ISO-8601"):
            transition_status(
                conn,
                sid,
                expected=S.PENDING,
                new=S.PROCESSING,
                lease_expires_at="2999-01-01T00:00:00.000000+01:00",
            )


def test_failure_is_recorded_and_recoverable(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        transition_status(
            conn, sid, expected=S.PENDING, new=S.PROCESSING, lease_expires_at=utc_iso_in(60)
        )
        transition_status(conn, sid, expected=S.PROCESSING, new=S.FAILED, error="boom")
        assert conn.execute(select(submissions.c.last_error)).scalar_one() == "boom"
        transition_status(conn, sid, expected=S.FAILED, new=S.PENDING)  # recoverable
        assert get_status(conn, sid) == S.PENDING


def test_state_change_and_audit_roll_back_together(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
    with pytest.raises(RuntimeError), engine.begin() as conn:
        transition_status(
            conn, sid, expected=S.PENDING, new=S.PROCESSING, lease_expires_at=utc_iso_in(60)
        )
        raise RuntimeError("worker crashed before commit")
    with engine.connect() as conn:
        assert get_status(conn, sid) == S.PENDING
        assert _count(conn, audit_log) == 1


# ---- database-level constraints -------------------------------------------------


def test_db_rejects_unknown_status(engine: Engine) -> None:
    with pytest.raises(IntegrityError), engine.begin() as conn:
        enqueue(conn, make_conversation())
        conn.execute(update(submissions).values(status="BOGUS"))


def test_db_rejects_out_of_range_risk_score(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            insert(evaluations).values(
                submission_id=sid,
                ruleset_version="1",
                decision="COMPLIANT",
                risk_score=1.5,
                confidence=0.5,
                latency_ms=1.0,
                created_at="t",
            )
        )


def test_db_rejects_empty_evidence_span_and_orphan_rows(engine: Engine) -> None:
    with pytest.raises(IntegrityError), engine.begin() as conn:
        conn.execute(
            insert(evidence).values(
                violation_id=1, turn_index=0, char_start=3, char_end=3, snippet="x"
            )
        )
    with pytest.raises(IntegrityError), engine.begin() as conn:  # FK: no such submission
        conn.execute(
            insert(audit_log).values(
                submission_id=999,
                event_type="X",
                payload="{}",
                prev_hash="0",
                entry_hash="h",
                created_at="t",
            )
        )


# ---- audit log integrity --------------------------------------------------------


def _seed(engine: Engine) -> None:
    with engine.begin() as conn:
        for i in range(3):
            enqueue(conn, make_conversation(cid=f"c{i}"))


def test_audit_log_blocks_update_and_delete(engine: Engine) -> None:
    _seed(engine)
    with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
        conn.execute(update(audit_log).values(payload="{}"))
    with pytest.raises(DBAPIError, match="append-only"), engine.begin() as conn:
        conn.execute(audit_log.delete())


def test_chain_verifies_when_intact(engine: Engine) -> None:
    _seed(engine)
    with engine.connect() as conn:
        result = verify_chain(conn)
    assert result.ok and result.entries_checked == 3


def test_chain_detects_tampering_even_if_triggers_are_bypassed(engine: Engine) -> None:
    """Defence in depth: a privileged actor who drops the trigger is still caught."""
    _seed(engine)
    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER audit_log_no_update"))
        conn.execute(
            text("UPDATE audit_log SET payload = :p WHERE id = 2"), {"p": '{"forged":true}'}
        )
    with engine.connect() as conn:
        result = verify_chain(conn)
    assert not result.ok and result.first_bad_id == 2
