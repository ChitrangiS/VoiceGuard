from tests.helpers import enqueue, make_conversation
from tests.stubs import StubEvaluator, compliant

from voiceguard.evaluation.metrics import TruthRow
from voiceguard.evaluation.runner import _predictions_for_truth
from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.queries import load_predictions


def test_read_model_preserves_distinct_submissions_with_same_external_id(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        first = enqueue(conn, make_conversation("shared", ("first content", "customer")))
        second = enqueue(conn, make_conversation("shared", ("changed content", "customer")))
    assert first.submission_id != second.submission_id
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(c, r)), settings)

    with engine.connect() as conn:
        rows = load_predictions(conn, "0.1.0")

    assert {row.submission_id for row in rows} == {first.submission_id, second.submission_id}
    assert {row.conversation_id for row in rows} == {"shared"}
    assert len({row.content_hash for row in rows}) == 2
    assert all(row.prediction.decision == "COMPLIANT" for row in rows)


def test_metrics_select_exact_content_when_external_id_was_reused(engine, settings) -> None:  # type: ignore[no-untyped-def]
    with engine.begin() as conn:
        enqueue(conn, make_conversation("shared", ("first content", "customer")))
        enqueue(conn, make_conversation("shared", ("changed content", "customer")))
    process_pending(engine, StubEvaluator("0.1.0", lambda c, r, n: compliant(c, r)), settings)
    with engine.connect() as conn:
        rows = load_predictions(conn, "0.1.0")

    truth = {
        "shared": TruthRow("shared", "family", "template", "COMPLIANT", frozenset(), frozenset())
    }
    expected = {"shared": next(row.content_hash for row in rows)}
    selected = _predictions_for_truth(rows, truth, expected)
    assert selected == {"shared": rows[0].prediction}
