import threading
import time
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import Engine, func, select
from tests.helpers import enqueue, make_conversation
from tests.stubs import StubEvaluator, compliant

from voiceguard.config import Settings
from voiceguard.pipeline.worker import ProcessSummary, process_pending
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.schema import evaluations, submissions


def _count(engine: Engine, table) -> int:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_parallel_workers_evaluate_each_submission_exactly_once(
    engine: Engine, settings: Settings
) -> None:
    """Invariant: concurrent workers never double-process a submission."""
    with engine.begin() as conn:
        for i in range(300):
            enqueue(conn, make_conversation(f"c{i}"))
    cfg = settings.model_copy(update={"batch_size": 25})
    evaluator = StubEvaluator("0.1.0", lambda c, r, n: (time.sleep(0.001), compliant(c, r))[1])

    with ThreadPoolExecutor(max_workers=4) as pool:
        summaries = list(pool.map(lambda _: process_pending(engine, evaluator, cfg), range(4)))

    total = ProcessSummary()
    for s in summaries:
        total.merge(s)
    assert total.processed == 300 and total.lost_claims == 0 and total.failed == 0
    assert len(evaluator.calls) == 300 and set(evaluator.calls.values()) == {1}
    assert _count(engine, evaluations) == 300
    with engine.connect() as conn:
        assert verify_chain(conn).ok
        assert (
            conn.execute(
                select(func.count()).where(submissions.c.status != "PROCESSED")
            ).scalar_one()
            == 0
        )


def test_slow_worker_that_outlives_its_lease_is_fenced_out(
    engine: Engine, settings: Settings
) -> None:
    """Worker A stalls past its lease; B recovers the job and finishes it. A's late result
    must be discarded: exactly one evaluation exists."""
    with engine.begin() as conn:
        enqueue(conn, make_conversation("slow"))
    cfg = settings.model_copy(update={"lease_seconds": 1, "batch_size": 1})
    gate = threading.Lock()
    first_call_done = {"seen": False}

    def fn(conv, ruleset, n):  # type: ignore[no-untyped-def]
        with gate:
            is_first = not first_call_done["seen"]
            first_call_done["seen"] = True
        if is_first:
            time.sleep(2.2)  # outlive the 1 s lease
        return compliant(conv, ruleset)

    evaluator = StubEvaluator("0.1.0", fn)
    results: dict[str, ProcessSummary] = {}
    a = threading.Thread(
        target=lambda: results.__setitem__("a", process_pending(engine, evaluator, cfg))
    )
    a.start()
    time.sleep(1.5)  # A is mid-evaluation and its lease has expired
    results["b"] = process_pending(engine, evaluator, cfg)
    a.join()

    assert results["b"].processed == 1 and results["b"].recovered_requeued == 1
    assert results["a"].lost_claims == 1 and results["a"].processed == 0
    assert _count(engine, evaluations) == 1
    with engine.connect() as conn:
        assert verify_chain(conn).ok
        assert conn.execute(select(submissions.c.status)).scalar_one() == "PROCESSED"
