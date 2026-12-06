import json
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select, update
from tests.helpers import enqueue, make_conversation
from tests.stubs import StubEvaluator, compliant, needs_review, violating

from voiceguard.cli import main
from voiceguard.config import Settings, get_settings
from voiceguard.dataset.edge_cases import edge_cases
from voiceguard.dataset.generator import generate_dataset
from voiceguard.domain.enums import ProcessingStatus
from voiceguard.domain.hashing import content_hash
from voiceguard.errors import StaleStateError, TransientError
from voiceguard.ingestion.files import iter_records
from voiceguard.pipeline.evaluator import PlaceholderEvaluator
from voiceguard.pipeline.submit import submit_records
from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.repositories import claim_pending, requeue_expired
from voiceguard.storage.results import record_evaluation
from voiceguard.storage.schema import audit_log, evaluations, evidence, submissions, violations

S = ProcessingStatus
TERMINAL = {S.PROCESSED.value, S.NEEDS_REVIEW.value, S.REJECTED.value, S.FAILED.value}


def _records(n: int = 40, seed: int = 21) -> list[str]:
    return [raw for raw, _ in generate_dataset(n, seed)]


def _statuses(engine: Engine) -> dict[str, int]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(submissions.c.status, func.count()).group_by(submissions.c.status)
        )
        return {s: c for s, c in rows}


def _count(engine: Engine, table) -> int:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def _row(engine: Engine, sid: int):  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        return conn.execute(select(submissions).where(submissions.c.id == sid)).one()


def _enqueue_one(engine: Engine, cid: str = "c1", ruleset: str = "0.1.0") -> int:
    with engine.begin() as conn:
        return enqueue(conn, make_conversation(cid), ruleset=ruleset).submission_id


# ------------------------------------------------------------------ submission ----
def test_mixed_batch_accounts_for_every_record(engine: Engine, settings: Settings) -> None:
    cases = edge_cases(settings)
    records = _records(40) + [c.raw for c in cases]
    summary = submit_records(engine, records, settings, chunk_size=17)
    expected_rejected = sum(1 for c in cases if not c.accepted)
    assert summary.total == len(records)
    assert summary.rejected == expected_rejected
    assert summary.accepted + summary.rejected + summary.duplicates == summary.total
    assert _count(engine, submissions) == summary.accepted + summary.rejected
    assert summary.reject_reasons["invalid_json"] >= 3


def test_resubmitting_a_batch_creates_no_new_records_or_audit_entries(
    engine: Engine, settings: Settings
) -> None:
    """Invariant: duplicate processing does not create duplicate audit records."""
    records = _records(30) + [c.raw for c in edge_cases(settings)]
    submit_records(engine, records, settings)
    before = (_count(engine, submissions), _count(engine, audit_log))
    again = submit_records(engine, records, settings)
    assert again.duplicates == again.total and again.accepted == again.rejected == 0
    assert (_count(engine, submissions), _count(engine, audit_log)) == before


def test_rejected_records_keep_reason_and_raw_text(engine: Engine, settings: Settings) -> None:
    submit_records(engine, ['{"truncated": '], settings)
    with engine.connect() as conn:
        row = conn.execute(select(submissions)).one()
    assert row.status == "REJECTED" and row.external_conversation_id is None
    assert row.last_error.startswith("invalid_json") and row.raw_payload == '{"truncated": '


# ------------------------------------------------------------------ processing ----
def test_every_submission_reaches_a_terminal_status(engine: Engine, settings: Settings) -> None:
    """Invariant 1: every processed conversation receives a valid terminal status."""
    records = _records(60) + [c.raw for c in edge_cases(settings)]
    submit_records(engine, records, settings)
    summary = process_pending(
        engine,
        PlaceholderEvaluator(settings.ruleset_version),
        settings.model_copy(update={"batch_size": 9}),
    )
    assert set(_statuses(engine)) <= TERMINAL
    assert summary.processed == _statuses(engine)["PROCESSED"]
    assert _count(engine, evaluations) == summary.processed
    with engine.connect() as conn:
        assert verify_chain(conn).ok


def test_violation_is_persisted_with_verifiable_evidence(
    engine: Engine, settings: Settings
) -> None:
    submit_records(engine, _records(10), settings)
    ev = StubEvaluator(settings.ruleset_version, lambda c, r, n: violating(c, r))
    summary = process_pending(engine, ev, settings)
    assert summary.processed == 10
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(violations)).scalar_one() == 10
        rows = conn.execute(
            select(
                evidence.c.snippet,
                evidence.c.char_start,
                evidence.c.char_end,
                submissions.c.raw_payload,
            ).select_from(evidence.join(violations).join(evaluations).join(submissions))
        ).all()
    assert len(rows) == 10
    for snippet, start, end, payload in rows:
        text = json.loads(payload)["turns"][0]["text"]
        assert text[start:end] == snippet  # evidence resolves to real transcript text


def test_needs_review_decision_maps_to_needs_review_status(
    engine: Engine, settings: Settings
) -> None:
    submit_records(engine, _records(5), settings)
    process_pending(
        engine,
        StubEvaluator(settings.ruleset_version, lambda c, r, n: needs_review(c, r)),
        settings,
    )
    assert _statuses(engine) == {"NEEDS_REVIEW": 5}


def test_evaluator_crash_is_recorded_and_isolated_from_the_batch(
    engine: Engine, settings: Settings
) -> None:
    """Invariant: failures are recorded; one bad conversation cannot abort the batch."""
    bad = _enqueue_one(engine, "bad")
    good = _enqueue_one(engine, "good")

    def fn(conv, ruleset, n):  # type: ignore[no-untyped-def]
        if conv.conversation_id == "bad":
            raise ValueError("model exploded")
        return compliant(conv, ruleset)

    summary = process_pending(engine, StubEvaluator("0.1.0", fn), settings)
    assert summary.failed == 1 and summary.processed == 1
    assert _row(engine, good).status == "PROCESSED"
    row = _row(engine, bad)
    assert (
        row.status == "FAILED"
        and "ValueError: model exploded" in row.last_error
        and row.attempts == 1
    )
    assert _count(engine, evaluations) == 1


def test_transient_errors_retry_then_fail_after_max_attempts(
    engine: Engine, settings: Settings
) -> None:
    sid = _enqueue_one(engine)

    def fn(conv, ruleset, n):  # type: ignore[no-untyped-def]
        raise TransientError("backend busy")

    summary = process_pending(
        engine, StubEvaluator("0.1.0", fn), settings.model_copy(update={"max_attempts": 3})
    )
    row = _row(engine, sid)
    assert row.status == "FAILED" and row.attempts == 3
    assert summary.retried == 2 and summary.failed == 1


def test_transient_error_then_success_is_processed(engine: Engine, settings: Settings) -> None:
    sid = _enqueue_one(engine)

    def fn(conv, ruleset, n):  # type: ignore[no-untyped-def]
        if n == 1:
            raise TransientError("blip")
        return compliant(conv, ruleset)

    summary = process_pending(engine, StubEvaluator("0.1.0", fn), settings)
    assert _row(engine, sid).status == "PROCESSED" and _row(engine, sid).attempts == 2
    assert summary.retried == 1 and summary.processed == 1


def test_fabricated_evidence_is_rejected_not_persisted(engine: Engine, settings: Settings) -> None:
    """Invariant: every stored violation has evidence that exists in the transcript."""
    sid = _enqueue_one(engine)
    ev = StubEvaluator("0.1.0", lambda c, r, n: violating(c, r, snippet="NOT-IN-TEXT"))
    process_pending(engine, ev, settings)
    row = _row(engine, sid)
    assert row.status == "FAILED" and "InvariantViolationError" in row.last_error
    assert _count(engine, violations) == 0 and _count(engine, evaluations) == 0


def test_verdict_for_wrong_conversation_is_rejected(engine: Engine, settings: Settings) -> None:
    sid = _enqueue_one(engine)
    other = make_conversation("someone-else")
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(other, r)), settings)
    assert _row(engine, sid).status == "FAILED"


def test_corrupt_stored_payload_fails_cleanly(engine: Engine, settings: Settings) -> None:
    from voiceguard.storage.repositories import enqueue_submission

    with engine.begin() as conn:
        res = enqueue_submission(
            conn, idempotency_key="k", external_conversation_id="x", content_hash="h",
            ruleset_version="0.1.0", raw_payload="not json at all",
        )  # fmt: skip
    summary = process_pending(engine, PlaceholderEvaluator("0.1.0"), settings)
    assert summary.failed == 1 and _row(engine, res.submission_id).status == "FAILED"


def test_jobs_for_another_ruleset_are_not_claimed(engine: Engine, settings: Settings) -> None:
    sid = _enqueue_one(engine, ruleset="old")
    summary = process_pending(engine, PlaceholderEvaluator("new"), settings)
    assert summary.processed == 0 and _row(engine, sid).status == "PENDING"


# -------------------------------------------------------------------- recovery ----
def _expire_lease(engine: Engine, sid: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            update(submissions)
            .where(submissions.c.id == sid)
            .values(lease_expires_at="2000-01-01T00:00:00.000000+00:00")
        )


def test_dead_worker_job_is_recovered_and_completed(engine: Engine, settings: Settings) -> None:
    """Invariant: processing failures are recoverable."""
    sid = _enqueue_one(engine)
    with engine.begin() as conn:  # a worker claims the job, then dies (never records a result)
        claim_pending(conn, ruleset_version="0.1.0", limit=10, lease_seconds=60)
    assert _row(engine, sid).status == "PROCESSING"
    # a live lease must NOT be stolen
    assert process_pending(engine, PlaceholderEvaluator("0.1.0"), settings).processed == 0
    _expire_lease(engine, sid)
    summary = process_pending(engine, PlaceholderEvaluator("0.1.0"), settings)
    assert summary.recovered_requeued == 1 and summary.processed == 1
    assert _row(engine, sid).status == "PROCESSED" and _row(engine, sid).attempts == 2


def test_job_that_keeps_killing_workers_is_eventually_failed(
    engine: Engine, settings: Settings
) -> None:
    sid = _enqueue_one(engine)
    with engine.begin() as conn:
        claim_pending(conn, ruleset_version="0.1.0", limit=1, lease_seconds=60)
        conn.execute(update(submissions).where(submissions.c.id == sid).values(attempts=3))
    _expire_lease(engine, sid)
    summary = process_pending(
        engine, PlaceholderEvaluator("0.1.0"), settings.model_copy(update={"max_attempts": 3})
    )
    assert summary.recovered_failed == 1 and _row(engine, sid).status == "FAILED"


def test_stale_worker_cannot_overwrite_a_newer_claim(engine: Engine, settings: Settings) -> None:
    """Fencing token: a worker that lost its lease is refused, and only one result exists."""
    sid = _enqueue_one(engine)
    conv = make_conversation()
    with engine.begin() as conn:
        (a,) = claim_pending(conn, ruleset_version="0.1.0", limit=1, lease_seconds=60)
    _expire_lease(engine, sid)
    with engine.begin() as conn:
        requeue_expired(conn, max_attempts=3)
        (b,) = claim_pending(conn, ruleset_version="0.1.0", limit=1, lease_seconds=60)
    assert (a.attempt, b.attempt) == (1, 2)
    verdict = compliant(conv, "0.1.0")
    with pytest.raises(StaleStateError), engine.begin() as conn:
        record_evaluation(conn, a, verdict, 1.0)
    with engine.begin() as conn:
        record_evaluation(conn, b, verdict, 1.0)
    assert _count(engine, evaluations) == 1 and _row(engine, sid).status == "PROCESSED"
    assert content_hash(conv)  # sanity: conv helper unchanged


# ------------------------------------------------------------- files and CLI ----
def test_file_readers(tmp_path: Path) -> None:
    jl = tmp_path / "a.jsonl"
    jl.write_text('{"a":1}\n\n   \nnot json\n{"b":2}\n', encoding="utf-8")
    assert list(iter_records(jl)) == ['{"a":1}', "not json", '{"b":2}']
    arr = tmp_path / "b.json"
    arr.write_text('[{"x":1},{"y":2}]', encoding="utf-8")
    assert [json.loads(r) for r in iter_records(arr)] == [{"x": 1}, {"y": 2}]
    wrapped = tmp_path / "c.json"
    wrapped.write_text('{"conversations":[{"z":3}]}', encoding="utf-8")
    assert [json.loads(r) for r in iter_records(wrapped)] == [{"z": 3}]
    broken = tmp_path / "d.json"
    broken.write_text("[{broken", encoding="utf-8")
    assert list(iter_records(broken)) == ["[{broken"]  # surfaces as one rejectable record
    txt = tmp_path / "e.txt"
    txt.write_text("Agent: hi\nCustomer: yo", encoding="utf-8")
    assert list(iter_records(txt)) == ["Agent: hi\nCustomer: yo"]


def test_cli_run_sample_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VOICEGUARD_DATABASE_URL", f"sqlite:///{tmp_path}/run.db")
    monkeypatch.setenv("VOICEGUARD_MODELS_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()
    try:
        assert main(["run-sample", "--n", "80", "--out-dir", str(tmp_path / "d")]) == 0
        report = json.loads(capsys.readouterr().out)
    finally:
        get_settings.cache_clear()
    assert report["ingest"]["accepted"] == 80 and report["audit_chain_ok"] is True
    assert set(report["status_counts"]) <= {"PROCESSED", "NEEDS_REVIEW"}
    assert report["metrics_all_templates"]["unprocessed"] == 0
    assert "in-sample" in report["metrics_note"]  # the honesty caveat is part of the output
    assert report["metrics_heldout_templates"]["n"] < report["metrics_all_templates"]["n"]
