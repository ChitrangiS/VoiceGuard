# VoiceGuard

VoiceGuard is a research prototype for continuously checking autonomous voice-agent
transcripts against safety policies and system invariants. It targets the Yubi Engineering
Campus Challenge, Problem 4. Its goal is auditable detection and safe workflow handling,
not a claim that automated text analysis can establish that a call is safe.

## What it does

Canonicalizes submitted text transcripts, detects policy concerns, attaches transcript
evidence, scores and enforces decisions, then persists submissions and evaluations with an
append-only hash-chained audit log. Decisions are `COMPLIANT`, `NEEDS_REVIEW`, or `VIOLATION`;
invalid inputs and processing failures remain visible as rejected or failed records.

## Architecture and data flow

`ingest -> normalize with source offsets -> deterministic policy rules + advisory ML -> score
-> enforce -> persist evaluation/evidence/audit`

The Python package under `src/voiceguard/` is divided into domain models/state transitions,
ingestion, detection, evaluation, pipeline workers, SQLite storage, and a FastAPI `/health`
foundation. YAML defines deterministic rules. The ML safety net uses pinned scikit-learn
dependencies and a reproducibly trained model artifact. Workers claim jobs in bounded batches
with expiring leases and fencing; evaluation runs outside write transactions. SQLite uses WAL
and serialized writers. See [docs/DESIGN.md](docs/DESIGN.md) for invariants and trade-offs.

## Setup (Python 3.12)

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Runtime and development packages are pinned in `requirements.txt` and
`requirements-dev.txt`. No external service or API key is required.

## Run and test

```bash
python -m voiceguard init-db
python -m voiceguard run-sample --n 300 --seed 7 --out-dir data/sample
python -m voiceguard check
python -m pytest
ruff check .
ruff format --check .
mypy
```

To isolate a smoke run from any existing database, set a separate SQLite path first:

```powershell
$env:VOICEGUARD_DATABASE_URL = "sqlite:///data/sample-smoke.db"
python -m voiceguard run-sample --n 100 --seed 9041 --out-dir data/sample-smoke
```

Docker builds the pinned runtime and trains its deterministic model at build time; `docker
run --rm voiceguard:latest` runs the default synthetic sample. `make test` builds and runs the
test image. The runtime image is non-root.

## Evaluation and benchmarks

The one-time frozen v1 evaluation artifacts are in
[`evaluation-results/frozen-adversarial-v1/`](evaluation-results/frozen-adversarial-v1/).
They record 55 synthetic conversations, primary flagged precision 0.6667, recall 0.3636,
F1 0.4706, FPR 0.2727 and FNR 0.6364. Evidence hit rate was 1.0. Runtime was 21.363 s,
or 2.5745 conversations/s for one end-to-end process including startup, model training,
database setup, ingestion and reporting. This is not sustained throughput. Two challenge
items influenced a prior detector rule change, so this result is not a blind holdout. The
dataset is synthetic text only and has elevated violation prevalence (33/55); it does not
estimate production precision or real-call safety. Full hashes and limitations are in
`report.json`.

Run the separate deterministic synthetic pipeline benchmark with:

```powershell
$env:PYTHONPATH = "src"
python scripts/benchmark_pipeline.py --n 200 --seed 48271
```

The benchmark creates isolated temporary SQLite databases, compares batch sizes and worker
counts, reports pipeline throughput and evaluator p50/p95/p99 latency, and measures Python
allocation peak with `tracemalloc`. Its recorded run is
[`evaluation-results/performance/benchmark.json`](evaluation-results/performance/benchmark.json).
It measures one Windows machine and synthetic workloads; it does not model sustained
production traffic, audio transcription, network delays, or native-library memory.

## Known limits

This prototype accepts text transcripts, not audio. Rule wording coverage and multilingual
semantics remain weak; the frozen set missed 21 of 33 violations when review decisions count
as flags. SQLite has one writer at a time, integrity verification scans stored records, and
the current read/integrity paths are not a horizontally scalable serving design. At 100,000
calls/day the arithmetic average is 1.16 calls/s, but burstiness, transcript length, retries,
auditing, and database contention require production-scale load tests. Do not infer production
capacity or safety from the prototype measurements.
