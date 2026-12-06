from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import Engine, func, select
from tests.helpers import enqueue, make_conversation

from voiceguard.domain.enums import ProcessingStatus
from voiceguard.errors import StaleStateError
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.repositories import transition_status
from voiceguard.storage.schema import audit_log, submissions
from voiceguard.timeutil import utc_iso_in

S = ProcessingStatus


def _count(engine: Engine, table) -> int:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_concurrent_duplicate_submissions_yield_one_record(engine: Engine) -> None:
    """Invariant: N concurrent identical submissions -> exactly 1 submission, 1 audit entry."""
    conv = make_conversation()

    def submit(_: int) -> bool:
        with engine.begin() as conn:
            return enqueue(conn, conv).created

    with ThreadPoolExecutor(max_workers=12) as pool:
        created = list(pool.map(submit, range(24)))

    assert sum(created) == 1
    assert _count(engine, submissions) == 1
    assert _count(engine, audit_log) == 1
    with engine.connect() as conn:
        assert conn.execute(select(submissions.c.duplicate_count)).scalar_one() == 23
        assert verify_chain(conn).ok


def test_concurrent_distinct_submissions_keep_audit_chain_valid(engine: Engine) -> None:
    def submit(i: int) -> None:
        with engine.begin() as conn:
            enqueue(conn, make_conversation(cid=f"conv-{i}"))

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(submit, range(60)))

    assert _count(engine, submissions) == 60
    assert _count(engine, audit_log) == 60
    with engine.connect() as conn:
        result = verify_chain(conn)
    assert result.ok and result.entries_checked == 60


def test_only_one_worker_can_claim_a_submission(engine: Engine) -> None:
    with engine.begin() as conn:
        sid = enqueue(conn, make_conversation()).submission_id

    def claim(_: int) -> str:
        try:
            with engine.begin() as conn:
                transition_status(
                    conn,
                    sid,
                    expected=S.PENDING,
                    new=S.PROCESSING,
                    lease_expires_at=utc_iso_in(60),
                )
            return "won"
        except StaleStateError:
            return "lost"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(claim, range(8)))

    assert outcomes.count("won") == 1 and outcomes.count("lost") == 7
    with engine.connect() as conn:
        assert conn.execute(select(submissions.c.attempts)).scalar_one() == 1
        assert verify_chain(conn).entries_checked == 2  # received + the single claim
