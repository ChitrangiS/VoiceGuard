"""Reproducible synthetic pipeline benchmark; never reads the frozen challenge set."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import threading
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from voiceguard.config import Settings
from voiceguard.dataset.generator import write_dataset
from voiceguard.evaluation.runner import build_evaluator
from voiceguard.ingestion.files import iter_records
from voiceguard.pipeline.submit import submit_records
from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.db import create_db_engine, init_db
from voiceguard.storage.schema import evaluations


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        # Nearest-rank percentile, with a one-based rank.
        index = max(0, min(len(ordered) - 1, int(len(ordered) * fraction + 0.999999) - 1))
        return round(ordered[index], 3)

    return {"p50": percentile(0.50), "p95": percentile(0.95), "p99": percentile(0.99)}


def _run_case(
    root: Path,
    model_dir: Path,
    evaluator: Any,
    *,
    n: int,
    seed: int,
    batch_size: int,
    workers: int,
) -> dict[str, Any]:
    case_dir = root / f"batch-{batch_size}-workers-{workers}"
    case_dir.mkdir()
    db_path = case_dir / "benchmark.sqlite"
    settings = Settings(
        database_url=f"sqlite:///{db_path.as_posix()}",
        models_dir=str(model_dir),
        batch_size=batch_size,
        lease_seconds=600,
        ruleset_version=evaluator.ruleset_version,
    )
    engine = create_db_engine(settings)
    init_db(engine)
    record_path, labels_path = write_dataset(case_dir / "dataset", n, seed, split="all")
    dataset_digest = hashlib.sha256(
        record_path.read_bytes() + b"\0" + labels_path.read_bytes()
    ).hexdigest()
    ingest_started = time.perf_counter()
    ingest = submit_records(engine, iter_records(record_path), settings)
    ingest_seconds = time.perf_counter() - ingest_started

    barrier = threading.Barrier(workers)
    summaries: list[Any] = []
    errors: list[str] = []

    def worker() -> None:
        try:
            barrier.wait()
            summaries.append(process_pending(engine, evaluator, settings))
        except Exception as exc:  # Capture a failed benchmark case in the report.
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [
        threading.Thread(target=worker, name=f"voiceguard-bench-{i}") for i in range(workers)
    ]
    tracemalloc.start()
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    process_seconds = time.perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    with engine.connect() as conn:
        latencies = list(conn.execute(select(evaluations.c.latency_ms)).scalars())
    processed = sum(summary.processed + summary.needs_review for summary in summaries)
    failed = sum(summary.failed + summary.retried + summary.lost_claims for summary in summaries)
    engine.dispose()
    return {
        "batch_size": batch_size,
        "workers": workers,
        "input_conversations": n,
        "dataset_records_labels_sha256": dataset_digest,
        "ingested": ingest.accepted,
        "ingest_seconds": round(ingest_seconds, 3),
        "processing_seconds": round(process_seconds, 3),
        "processing_throughput_per_second": round(processed / process_seconds, 3)
        if process_seconds
        else None,
        "completed": processed,
        "failed_or_lost": failed,
        "evaluation_latency_ms": _percentiles([float(x) for x in latencies]),
        "python_tracemalloc_peak_mib": round(peak_bytes / (1024 * 1024), 3),
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=300, help="synthetic conversations per case")
    parser.add_argument("--seed", type=int, default=48271)
    parser.add_argument(
        "--out", type=Path, default=Path("evaluation-results/performance/benchmark.json")
    )
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")

    with tempfile.TemporaryDirectory(prefix="voiceguard-benchmark-") as temp:
        root = Path(temp)
        model_dir = root / "models"
        # Training/loading is deliberately outside the timed pipeline cases.
        base_settings = Settings(models_dir=str(model_dir))
        evaluator = build_evaluator(base_settings)
        cases = [
            _run_case(
                root,
                model_dir,
                evaluator,
                n=args.n,
                seed=args.seed,
                batch_size=batch,
                workers=workers,
            )
            for batch, workers in ((1, 1), (25, 1), (100, 1), (100, 2), (100, 4))
        ]

    commit = "unknown"
    try:
        import subprocess

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    output = {
        "benchmark": "synthetic pipeline throughput and worker contention",
        "measured_at_utc": datetime.now(UTC).isoformat(),
        "project_base_commit_sha": commit,
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dataset": "fresh deterministic synthetic data; challenge_set() is never imported or read",
        "seed": args.seed,
        "conversations_per_case": args.n,
        "latency_definition": ("Per-evaluation worker latency; excludes ingest and queue wait."),
        "memory_definition": (
            "Python allocation peak; excludes native allocations and OS page cache."
        ),
        "cases": cases,
        "limitations": [
            "Single-machine benchmark; results are not a production capacity guarantee.",
            "SQLite serializes writers; workers may contend on claim and persist transactions.",
            "The benchmark reports processing throughput separately from ingest time.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Benchmark report: {args.out}")
    return 0 if all(not case["errors"] and case["completed"] == args.n for case in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
