"""Command-line entry point: python -m voiceguard <command>."""

import argparse
import json
import sys
import time
from pathlib import Path

from voiceguard import __version__
from voiceguard.config import get_settings
from voiceguard.dataset.generator import write_dataset
from voiceguard.detection.ml import get_or_train_model
from voiceguard.evaluation.metrics import compute_report
from voiceguard.evaluation.runner import (
    build_evaluator,
    compact,
    heldout_only,
    run_challenge,
    run_labeled_evaluation,
)
from voiceguard.ingestion.files import iter_records
from voiceguard.logging_setup import configure_logging
from voiceguard.pipeline.submit import submit_records
from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.db import create_db_engine, get_schema_version, init_db
from voiceguard.storage.integrity import verify_integrity


def _cmd_init_db(_args: argparse.Namespace) -> int:
    engine = create_db_engine(get_settings())
    init_db(engine)
    print(f"database ready (schema v{get_schema_version(engine)})")
    return 0


def _cmd_check(_args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    with engine.connect() as conn:
        integrity = verify_integrity(conn)
    chain = integrity.audit_chain
    report = {
        "voiceguard_version": __version__,
        "ruleset_version": settings.ruleset_version,
        "schema_version": get_schema_version(engine),
        "database_url": settings.database_url,
        "audit_chain_ok": chain.ok,
        "audit_entries": chain.entries_checked,
        "integrity_ok": integrity.ok,
        "integrity_issues": [issue.__dict__ for issue in integrity.issues],
    }
    print(json.dumps(report, indent=2))
    return 0 if integrity.ok else 1


def _cmd_verify_audit(_args: argparse.Namespace) -> int:
    engine = create_db_engine(get_settings())
    with engine.connect() as conn:
        result = verify_chain(conn)
    if result.ok:
        print(f"audit chain OK ({result.entries_checked} entries)")
        return 0
    print(f"audit chain BROKEN at entry id={result.first_bad_id}", file=sys.stderr)
    return 1


def _status_counts(engine) -> dict[str, int]:  # type: ignore[no-untyped-def]
    from sqlalchemy import func, select

    from voiceguard.storage.schema import submissions

    with engine.connect() as conn:
        rows = conn.execute(
            select(submissions.c.status, func.count()).group_by(submissions.c.status)
        ).all()
    return {status: count for status, count in rows}


def _cmd_generate(args: argparse.Namespace) -> int:
    records, labels = write_dataset(Path(args.out_dir), args.n, args.seed)
    print(f"wrote {records} and {labels}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    evaluator = build_evaluator(settings, use_ml=not args.no_ml)
    run_settings = settings.model_copy(update={"ruleset_version": evaluator.ruleset_version})
    summary = submit_records(engine, iter_records(Path(args.path)), run_settings)
    print(
        json.dumps({**summary.__dict__, "reject_reasons": dict(summary.reject_reasons)}, indent=2)
    )
    return 0


def _cmd_process(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    evaluator = build_evaluator(settings, use_ml=not args.no_ml)
    summary = process_pending(engine, evaluator, settings)
    print(json.dumps(summary.__dict__, indent=2))
    return 0


def _cmd_train_model(_args: argparse.Namespace) -> int:
    settings = get_settings()
    model = get_or_train_model(Path(settings.models_dir), settings)
    print(f"model {model.model_id[:16]} ready ({model.config['rows']} training turns)")
    return 0


def _cmd_run_sample(args: argparse.Namespace) -> int:
    """End to end: build evaluator -> generate -> ingest -> process -> audit check -> metrics."""
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    started = time.perf_counter()
    evaluator = build_evaluator(settings)
    run = run_labeled_evaluation(
        engine,
        settings,
        evaluator,
        n=args.n,
        seed=args.seed,
        split="all",
        out_dir=Path(args.out_dir),
    )
    with engine.connect() as conn:
        chain = verify_chain(conn)
    held = compute_report(heldout_only(run.truth), run.preds)
    report = {
        "ruleset_version": evaluator.ruleset_version,
        "ingest": {**run.ingest.__dict__, "reject_reasons": dict(run.ingest.reject_reasons)},
        "process": run.process.__dict__,
        "status_counts": _status_counts(engine),
        "audit_chain_ok": chain.ok,
        "audit_entries": chain.entries_checked,
        "metrics_note": (
            "Synthetic data. Rules were written while seeing all templates, so 'all_templates' is "
            "in-sample for rules; the ML was trained on non-held-out templates only."
        ),
        "metrics_all_templates": compact(run.report),
        "metrics_heldout_templates": compact(held),
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    print(json.dumps(report, indent=2))
    return 0 if chain.ok and run.report.unprocessed == 0 else 1


def _cmd_evaluate(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    variants = (
        [("rules+ml", True), ("rules_only", False)] if args.ablation else [("rules+ml", True)]
    )
    results = {}
    for name, use_ml in variants:
        evaluator = build_evaluator(settings, use_ml=use_ml)
        if args.challenge:
            run = run_challenge(engine, settings, evaluator)
            results[name] = compact(run.report)
            wrong = [
                {
                    "id": cid,
                    "truth": t.decision,
                    "pred": run.preds[cid].decision,
                    "family": t.family,
                }
                for cid, t in run.truth.items()
                if run.preds.get(cid) is None or run.preds[cid].decision != t.decision
            ]
            results[name]["misclassified"] = wrong
            continue
        run = run_labeled_evaluation(
            engine, settings, evaluator, n=args.n, seed=args.seed, split=args.split,
            out_dir=Path(args.out_dir) / f"eval-{args.seed}",
        )  # fmt: skip
        results[name] = compact(run.report)
    print(json.dumps(results, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="voiceguard")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create the database schema").set_defaults(func=_cmd_init_db)
    sub.add_parser("check", help="initialise and report system status").set_defaults(
        func=_cmd_check
    )
    sub.add_parser("verify-audit", help="verify the audit hash chain").set_defaults(
        func=_cmd_verify_audit
    )
    gen = sub.add_parser("generate-data", help="write a synthetic dataset + labels")
    gen.add_argument("--n", type=int, default=1000)
    gen.add_argument("--seed", type=int, default=7)
    gen.add_argument("--out-dir", default="data/sample")
    gen.set_defaults(func=_cmd_generate)
    ing = sub.add_parser("ingest", help="submit a .jsonl/.json/.txt file")
    ing.add_argument("path")
    ing.add_argument("--no-ml", action="store_true", help="deterministic rules only")
    ing.set_defaults(func=_cmd_ingest)
    proc = sub.add_parser("process", help="process all pending submissions")
    proc.add_argument("--no-ml", action="store_true", help="deterministic rules only")
    proc.set_defaults(func=_cmd_process)
    sub.add_parser("train-model", help="train (or load) the ML artifact").set_defaults(
        func=_cmd_train_model
    )
    ev = sub.add_parser("evaluate", help="generate labelled data, run the system, print metrics")
    ev.add_argument("--n", type=int, default=1500)
    ev.add_argument("--seed", type=int, default=2002)
    ev.add_argument("--split", choices=["all", "train", "heldout"], default="heldout")
    ev.add_argument("--out-dir", default="data/eval")
    ev.add_argument("--ablation", action="store_true", help="also run rules-only for comparison")
    ev.add_argument("--challenge", action="store_true", help="run the frozen challenge set instead")
    ev.set_defaults(func=_cmd_evaluate)
    run = sub.add_parser("run-sample", help="generate, ingest and process a sample end to end")
    run.add_argument("--n", type=int, default=1000)
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--out-dir", default="data/sample")
    run.set_defaults(func=_cmd_run_sample)
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    return int(args.func(args))
