"""Read-side queries used by the evaluation harness (and later the API)."""

from dataclasses import dataclass

from sqlalchemy import Connection, select

from voiceguard.evaluation.metrics import UNPROCESSED, PredRow
from voiceguard.storage.schema import evaluations, evidence, submissions, violations


@dataclass(frozen=True)
class SubmissionPrediction:
    """One result per persisted submission; external IDs are not assumed unique."""

    submission_id: int
    conversation_id: str
    content_hash: str
    ruleset_version: str
    prediction: PredRow


def load_predictions(conn: Connection, ruleset_version: str) -> list[SubmissionPrediction]:
    """Return every submission for the ruleset without collapsing shared conversation IDs.

    Submissions that did not produce an evaluation carry an UNPROCESSED prediction. A
    caller that needs one row per external ID must make and validate that selection.
    """
    base = conn.execute(
        select(
            submissions.c.id,
            submissions.c.external_conversation_id,
            submissions.c.content_hash,
            submissions.c.ruleset_version,
            evaluations.c.decision,
        )
        .select_from(
            submissions.outerjoin(evaluations, evaluations.c.submission_id == submissions.c.id)
        )
        .where(
            submissions.c.ruleset_version == ruleset_version,
            submissions.c.external_conversation_id.is_not(None),
        )
    ).all()
    by_sub = {
        r.id: (
            r.external_conversation_id,
            r.content_hash,
            r.ruleset_version,
            r.decision or UNPROCESSED,
        )
        for r in base
    }

    cats: dict[int, set[str]] = {}
    turns: dict[int, set[int]] = {}
    rows = conn.execute(
        select(
            evaluations.c.submission_id, violations.c.category, evidence.c.turn_index
        ).select_from(
            evaluations.join(violations, violations.c.evaluation_id == evaluations.c.id).outerjoin(
                evidence, evidence.c.violation_id == violations.c.id
            )
        )
    ).all()
    for sid, category, turn in rows:
        cats.setdefault(sid, set()).add(category)
        if turn is not None:
            turns.setdefault(sid, set()).add(turn)
    return [
        SubmissionPrediction(
            submission_id=sid,
            conversation_id=cid,
            content_hash=digest,
            ruleset_version=version,
            prediction=PredRow(
                decision, frozenset(cats.get(sid, ())), frozenset(turns.get(sid, ()))
            ),
        )
        for sid, (cid, digest, version, decision) in sorted(by_sub.items())
        if cid is not None
    ]
