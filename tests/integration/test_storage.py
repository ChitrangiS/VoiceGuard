import pytest
from sqlalchemy import Engine, func, insert, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError
from tests.helpers import enqueue, make_conversation

from voiceguard.domain.enums import ALLOWED_TRANSITIONS, ProcessingStatus
from voiceguard.errors import InvalidTransitionError, StaleStateError
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.db import get_schema_version, init_db
from voiceguard.storage.repositories import get_status, transition_status
from voiceguard.storage.schema import SCHEMA_VERSION, audit_log, evaluations, evidence, submissions

S = ProcessingStatus


def _count(conn, table) -> int:  # type: ignore[no-untyped-def]
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_init_db_is_idempotent(engine: Engine) -> None:
    init_db(engine)
    init_db(engine)
    assert get_schema_version(engine) == SCHEMA_VERSION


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
        transition_status(conn, sid, expected=S.PENDING, new=S.PROCESSING)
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


def test_failure_is_recorded_and_recoverable(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
        transition_status(conn, sid, expected=S.PENDING, new=S.PROCESSING)
        transition_status(conn, sid, expected=S.PROCESSING, new=S.FAILED, error="boom")
        assert conn.execute(select(submissions.c.last_error)).scalar_one() == "boom"
        transition_status(conn, sid, expected=S.FAILED, new=S.PENDING)  # recoverable
        assert get_status(conn, sid) == S.PENDING


def test_state_change_and_audit_roll_back_together(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id
    with pytest.raises(RuntimeError), engine.begin() as conn:
        transition_status(conn, sid, expected=S.PENDING, new=S.PROCESSING)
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
