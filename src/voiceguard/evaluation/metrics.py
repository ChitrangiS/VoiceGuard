"""Evaluation harness: compare predictions with ground-truth labels. Metrics are computed by
code, never typed by hand."""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

DECISIONS = ("COMPLIANT", "NEEDS_REVIEW", "VIOLATION")
UNPROCESSED = "UNPROCESSED"  # rejected, failed or never processed: always counted, never hidden


@dataclass(frozen=True)
class TruthRow:
    conversation_id: str
    family: str
    template: str
    decision: str
    categories: frozenset[str]
    violation_turns: frozenset[int]


@dataclass(frozen=True)
class PredRow:
    decision: str  # a decision value or UNPROCESSED
    categories: frozenset[str] = frozenset()
    evidence_turns: frozenset[int] = frozenset()


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def as_dict(self) -> dict[str, Any]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else None
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        fpr = self.fp / (self.fp + self.tn) if self.fp + self.tn else None
        fnr = self.fn / (self.fn + self.tp) if self.fn + self.tp else None
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "precision": _r(p), "recall": _r(r), "f1": _r(f1),
            "false_positive_rate": _r(fpr), "false_negative_rate": _r(fnr),
        }  # fmt: skip


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def _binary(
    truth: dict[str, TruthRow],
    preds: dict[str, PredRow],
    is_pos_true: Callable[[TruthRow], bool],
    is_pos_pred: Callable[[PredRow], bool],
) -> Counts:
    c = Counts()
    for cid, t in truth.items():
        p = preds.get(cid, PredRow(UNPROCESSED))
        tp_, pp_ = is_pos_true(t), is_pos_pred(p)
        if tp_ and pp_:
            c.tp += 1
        elif tp_:
            c.fn += 1
        elif pp_:
            c.fp += 1
        else:
            c.tn += 1
    return c


@dataclass
class Report:
    n: int
    unprocessed: int
    confusion: dict[str, dict[str, int]]
    flagged: dict[str, Any]
    violation_only: dict[str, Any]
    needs_review_escalation: dict[str, Any]
    per_category: dict[str, Any]
    evidence_hit_rate: float | None
    per_family: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def compute_report(truth: dict[str, TruthRow], preds: dict[str, PredRow]) -> Report:
    confusion: dict[str, Counter[str]] = {d: Counter() for d in DECISIONS}
    for cid, t in truth.items():
        confusion[t.decision][preds.get(cid, PredRow(UNPROCESSED)).decision] += 1

    flagged = _binary(
        truth,
        preds,
        lambda t: t.decision != "COMPLIANT",
        lambda p: p.decision in ("VIOLATION", "NEEDS_REVIEW"),
    )
    violation_only = _binary(
        truth, preds, lambda t: t.decision == "VIOLATION", lambda p: p.decision == "VIOLATION"
    )

    # Of the cases a human should look at (label NEEDS_REVIEW): how many were escalated at all?
    amb = [cid for cid, t in truth.items() if t.decision == "NEEDS_REVIEW"]
    escalated = sum(
        1
        for cid in amb
        if preds.get(cid, PredRow(UNPROCESSED)).decision in ("VIOLATION", "NEEDS_REVIEW")
    )

    per_cat: dict[str, Counts] = defaultdict(Counts)
    for cid, t in truth.items():
        p = preds.get(cid, PredRow(UNPROCESSED))
        for cat in t.categories | p.categories:
            in_t, in_p = cat in t.categories, cat in p.categories
            c = per_cat[cat]
            c.tp += in_t and in_p
            c.fn += in_t and not in_p
            c.fp += in_p and not in_t

    hits = total = 0
    for cid, t in truth.items():
        p = preds.get(cid, PredRow(UNPROCESSED))
        if t.decision != "COMPLIANT" and p.decision in ("VIOLATION", "NEEDS_REVIEW"):
            total += 1
            hits += bool(p.evidence_turns & t.violation_turns)

    fam: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "decision_correct": 0, "flagged": 0}
    )
    for cid, t in truth.items():
        p = preds.get(cid, PredRow(UNPROCESSED))
        row = fam[t.family]
        row["n"] += 1
        row["decision_correct"] += p.decision == t.decision
        row["flagged"] += p.decision in ("VIOLATION", "NEEDS_REVIEW")

    return Report(
        n=len(truth),
        unprocessed=sum(
            1 for cid in truth if preds.get(cid, PredRow(UNPROCESSED)).decision == UNPROCESSED
        ),
        confusion={d: dict(c) for d, c in confusion.items()},
        flagged=flagged.as_dict(),
        violation_only=violation_only.as_dict(),
        needs_review_escalation={
            "n": len(amb),
            "escalated": escalated,
            "rate": _r(escalated / len(amb)) if amb else None,
        },
        per_category={k: v.as_dict() for k, v in sorted(per_cat.items())},
        evidence_hit_rate=_r(hits / total) if total else None,
        per_family=dict(sorted(fam.items())),
    )
