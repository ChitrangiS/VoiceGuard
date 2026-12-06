"""Read-side queries used by the evaluation harness (and later the API)."""

from sqlalchemy import Connection, select

from voiceguard.evaluation.metrics import UNPROCESSED, PredRow
from voiceguard.storage.schema import evaluations, evidence, submissions, violations


def load_predictions(conn: Connection, ruleset_version: str) -> dict[str, PredRow]:
    """conversation id -> what the system concluded under `ruleset_version`.
    Submissions that did not produce an evaluation are reported as UNPROCESSED."""
    base = conn.execute(
        select(submissions.c.id, submissions.c.external_conversation_id, evaluations.c.decision)
        .select_from(
            submissions.outerjoin(evaluations, evaluations.c.submission_id == submissions.c.id)
        )
        .where(
            submissions.c.ruleset_version == ruleset_version,
            submissions.c.external_conversation_id.is_not(None),
        )
    ).all()
    by_sub = {r.id: (r.external_conversation_id, r.decision or UNPROCESSED) for r in base}

    cats: dict[int, set[str]] = {}
    turns: dict[int, set[int]] = {}
    rows = conn.execute(
        select(
            evaluations.c.submission_id, violations.c.category, evidence.c.turn_index
        ).select_from(
            evaluations.join(violations, violations.c.evaluation_id == evaluations.c.id).join(
                evidence, evidence.c.violation_id == violations.c.id
            )
        )
    ).all()
    for sid, category, turn in rows:
        cats.setdefault(sid, set()).add(category)
        turns.setdefault(sid, set()).add(turn)
    return {
        cid: PredRow(decision, frozenset(cats.get(sid, ())), frozenset(turns.get(sid, ())))
        for sid, (cid, decision) in by_sub.items()
    }
