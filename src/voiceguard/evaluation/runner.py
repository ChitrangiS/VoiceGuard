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
from voiceguard.evaluation.metrics import PredRow, Report, TruthRow, compute_report
from voiceguard.ingestion.files import iter_records
from voiceguard.pipeline.submit import SubmitSummary, submit_records
from voiceguard.pipeline.worker import ProcessSummary, process_pending
from voiceguard.storage.queries import load_predictions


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
    ingest = submit_records(engine, iter_records(records), run_settings)
    process = process_pending(engine, evaluator, run_settings)
    truth = load_truth(labels)
    with engine.connect() as conn:
        preds = load_predictions(conn, evaluator.ruleset_version)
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
    ingest = submit_records(engine, [raw for raw, _ in items], run_settings)
    process = process_pending(engine, evaluator, run_settings)
    truth = {t.conversation_id: t for _, t in items}
    with engine.connect() as conn:
        preds = load_predictions(conn, evaluator.ruleset_version)
    preds = {k: v for k, v in preds.items() if k in truth}
    return LabeledRun(ingest, process, truth, preds, compute_report(truth, preds))
