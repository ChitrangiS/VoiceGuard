"""Orchestration shared by the CLI and tests: build evaluator -> labelled run -> metrics."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine

from voiceguard.config import Settings
from voiceguard.dataset.generator import HELDOUT_TEMPLATES, Split, write_dataset
from voiceguard.detection.engine import LayeredEvaluator
from voiceguard.detection.ml import MLClassifierScorer, get_or_train_model
from voiceguard.detection.pack import load_pack
from voiceguard.domain.hashing import content_hash
from voiceguard.errors import InvariantViolationError
from voiceguard.evaluation.metrics import PredRow, Report, TruthRow, compute_report
from voiceguard.ingestion.files import iter_records
from voiceguard.ingestion.parser import IngestAccepted, ingest_record
from voiceguard.pipeline.submit import SubmitSummary, submit_records
from voiceguard.pipeline.worker import ProcessSummary, process_pending
from voiceguard.storage.queries import SubmissionPrediction, load_predictions


def build_evaluator(settings: Settings, *, use_ml: bool = True) -> LayeredEvaluator:
    pack = load_pack(Path(settings.policy_pack_path))
    ml = (
        MLClassifierScorer(get_or_train_model(Path(settings.models_dir), settings))
        if use_ml
        else None
    )
    return LayeredEvaluator(pack, ml=ml)


def load_truth(labels_path: Path) -> dict[str, TruthRow]:
    truth: dict[str, TruthRow] = {}
    with labels_path.open(encoding="utf-8") as handle:
        for line in handle:
            d = json.loads(line)
            truth[d["conversation_id"]] = TruthRow(
                conversation_id=d["conversation_id"],
                family=d["family"],
                template=d["template"],
                decision=d["decision"],
                categories=frozenset(d["categories"]),
                violation_turns=frozenset(d["violation_turns"]),
            )
    return truth


@dataclass
class LabeledRun:
    ingest: SubmitSummary
    process: ProcessSummary
    truth: dict[str, TruthRow]
    preds: dict[str, PredRow]
    report: Report


def subset(truth: dict[str, TruthRow], keep: Callable[[TruthRow], bool]) -> dict[str, TruthRow]:
    return {k: v for k, v in truth.items() if keep(v)}


def heldout_only(truth: dict[str, TruthRow]) -> dict[str, TruthRow]:
    return subset(truth, lambda t: t.template in HELDOUT_TEMPLATES)


def _predictions_for_truth(
    rows: list[SubmissionPrediction],
    truth: dict[str, TruthRow],
    expected_content_hashes: dict[str, str],
) -> dict[str, PredRow]:
    """Select only the exact dataset content; never collapse different submissions."""
    selected: dict[str, PredRow] = {}
    for row in rows:
        if (
            row.conversation_id not in truth
            or expected_content_hashes.get(row.conversation_id) != row.content_hash
        ):
            continue
        if row.conversation_id in selected:
            raise InvariantViolationError(
                "multiple submissions share evaluation conversation ID "
                f"{row.conversation_id!r}; metrics require an explicit content selection"
            )
        selected[row.conversation_id] = row.prediction
    return selected


def _expected_content_hashes(records: Path, settings: Settings) -> dict[str, str]:
    """Derive exact identities for the generated records used by this evaluation run."""
    hashes: dict[str, str] = {}
    for raw in iter_records(records):
        result = ingest_record(raw, settings)
        if not isinstance(result, IngestAccepted):
            continue
        digest = content_hash(result.conversation)
        conversation_id = result.conversation.conversation_id
        previous = hashes.get(conversation_id)
        if previous is not None and previous != digest:
            raise InvariantViolationError(
                "evaluation input reuses conversation ID with different content: "
                f"{conversation_id!r}"
            )
        hashes[conversation_id] = digest
    return hashes


def run_labeled_evaluation(
    engine: Engine,
    settings: Settings,
    evaluator: LayeredEvaluator,
    *,
    n: int,
    seed: int,
    split: Split,
    out_dir: Path,
) -> LabeledRun:
    # The evaluator's ruleset version is part of every idempotency key, so runs under
    # different rules/models never collide.
    run_settings = settings.model_copy(update={"ruleset_version": evaluator.ruleset_version})
    records, labels = write_dataset(out_dir, n, seed, split=split)
    expected_hashes = _expected_content_hashes(records, run_settings)
    ingest = submit_records(engine, iter_records(records), run_settings)
    process = process_pending(engine, evaluator, run_settings)
    truth = load_truth(labels)
    with engine.connect() as conn:
        rows = load_predictions(conn, evaluator.ruleset_version)
    preds = _predictions_for_truth(rows, truth, expected_hashes)
    return LabeledRun(ingest, process, truth, preds, compute_report(truth, preds))


def compact(report: Report) -> dict[str, object]:
    d = report.as_dict()
    d["per_category"] = {
        k: {m: v[m] for m in ("tp", "fp", "fn", "precision", "recall", "f1")}
        for k, v in report.per_category.items()
    }
    d.pop("per_family")
    return d


def run_challenge(engine: Engine, settings: Settings, evaluator: LayeredEvaluator) -> LabeledRun:
    """Run the frozen challenge set through the full pipeline."""
    from voiceguard.dataset.challenge import challenge_set

    items = challenge_set()
    run_settings = settings.model_copy(update={"ruleset_version": evaluator.ruleset_version})
    expected_hashes: dict[str, str] = {}
    for raw, truth_row in items:
        result = ingest_record(raw, run_settings)
        if not isinstance(result, IngestAccepted):
            raise InvariantViolationError(
                f"frozen challenge input {truth_row.conversation_id!r} is no longer accepted"
            )
        expected_hashes[truth_row.conversation_id] = content_hash(result.conversation)
    ingest = submit_records(engine, [raw for raw, _ in items], run_settings)
    process = process_pending(engine, evaluator, run_settings)
    truth = {t.conversation_id: t for _, t in items}
    with engine.connect() as conn:
        rows = load_predictions(conn, evaluator.ruleset_version)
    preds = _predictions_for_truth(rows, truth, expected_hashes)
    return LabeledRun(ingest, process, truth, preds, compute_report(truth, preds))
