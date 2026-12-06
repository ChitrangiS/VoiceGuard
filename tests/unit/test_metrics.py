from voiceguard.evaluation.metrics import UNPROCESSED, PredRow, TruthRow, compute_report


def T(cid: str, decision: str, cats=(), turns=(), family="f") -> TruthRow:  # type: ignore[no-untyped-def]
    return TruthRow(cid, family, f"{family}/t", decision, frozenset(cats), frozenset(turns))


def test_hand_checked_example() -> None:
    truth = {
        "a": T("a", "VIOLATION", ["X"], [2]),
        "b": T("b", "VIOLATION", ["X"], [3]),
        "c": T("c", "COMPLIANT"),
        "d": T("d", "COMPLIANT"),
        "e": T("e", "NEEDS_REVIEW", ["Y"], [1]),
    }
    preds = {
        "a": PredRow("VIOLATION", frozenset({"X"}), frozenset({2})),  # correct, evidence hit
        "b": PredRow("COMPLIANT"),  # false negative
        "c": PredRow("VIOLATION", frozenset({"Z"}), frozenset({5})),  # false positive
        "d": PredRow("COMPLIANT"),
        "e": PredRow("NEEDS_REVIEW", frozenset({"Y"}), frozenset({9})),  # flagged, evidence miss
    }
    r = compute_report(truth, preds)
    assert r.confusion["VIOLATION"] == {"VIOLATION": 1, "COMPLIANT": 1}
    assert r.confusion["COMPLIANT"] == {"VIOLATION": 1, "COMPLIANT": 1}
    f = r.flagged
    assert (f["tp"], f["fp"], f["fn"], f["tn"]) == (2, 1, 1, 1)
    assert f["precision"] == round(2 / 3, 4) and f["recall"] == round(2 / 3, 4)
    assert f["false_positive_rate"] == 0.5 and f["false_negative_rate"] == round(1 / 3, 4)
    v = r.violation_only
    assert (v["tp"], v["fp"], v["fn"], v["tn"]) == (1, 1, 1, 2)
    assert r.per_category["X"]["tp"] == 1 and r.per_category["X"]["fn"] == 1
    assert r.per_category["Z"]["fp"] == 1 and r.per_category["Y"]["tp"] == 1
    assert r.needs_review_escalation == {"n": 1, "escalated": 1, "rate": 1.0}
    assert r.evidence_hit_rate == 0.5  # a hit, e miss


def test_missing_predictions_are_counted_never_hidden() -> None:
    truth = {"a": T("a", "VIOLATION", ["X"], [1]), "b": T("b", "COMPLIANT")}
    r = compute_report(truth, {})
    assert r.unprocessed == 2
    assert r.confusion["VIOLATION"] == {UNPROCESSED: 1}
    assert r.flagged["fn"] == 1 and r.flagged["tn"] == 1  # an unprocessed violation is a miss


def test_empty_classes_give_none_not_division_errors() -> None:
    r = compute_report({"a": T("a", "COMPLIANT")}, {"a": PredRow("COMPLIANT")})
    assert r.flagged["precision"] is None and r.flagged["recall"] is None
    assert r.flagged["false_positive_rate"] == 0.0
