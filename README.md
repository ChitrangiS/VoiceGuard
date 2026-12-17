# VoiceGuard

VoiceGuard is a Python-based AI voice-agent safety monitoring and verification framework designed to identify policy violations in conversation transcripts.

It combines deterministic policy rules and machine learning to detect sensitive information exposure, misleading claims, prompt-injection attempts, missing disclosures, and other safety risks.

The system provides evidence-backed compliance decisions, asynchronous processing, idempotent ingestion, concurrency control, and tamper-evident audit logging.

## What It Does

VoiceGuard processes submitted text transcripts through a multi-stage safety verification pipeline. It normalizes conversation data, detects policy violations, attaches supporting transcript evidence, calculates risk scores, and determines an appropriate compliance decision.

Each evaluation produces one of three outcomes:

- `COMPLIANT` – No significant policy violations detected.
- `NEEDS_REVIEW` – Suspicious or uncertain behaviour requiring human review.
- `VIOLATION` – A mandatory safety rule or sufficiently strong detection condition has been triggered.

Invalid inputs and processing failures are also recorded as rejected or failed submissions, ensuring that processing outcomes remain traceable.

## Architecture and Data Flow

```text
Transcript Ingestion
        |
        v
Text Normalization
(Source Offset Tracking)
        |
        v
Detection Engine
  |             |
  v             v
Rule-Based     ML-Based
Detection      Detection
  |             |
  +------+------+
         |
         v
    Risk Scoring
         |
         v
    Enforcement
         |
         v
   Evaluation &
   Evidence Storage
         |
         v
   Audit Logging
```

The Python package under `src/voiceguard/` is organized into domain models and state transitions, ingestion, detection, evaluation, pipeline workers, SQLite storage, and a FastAPI health endpoint.

### Detection Engine

VoiceGuard uses a layered detection approach:

**1. Deterministic Rule-Based Detection**

- YAML-based configurable safety policies.
- Sensitive information requests and disclosures.
- Missing mandatory disclosures.
- Misleading or contradictory financial statements.
- Pattern-based checks and validation of structured identifiers.

**2. Machine Learning Detection**

- TF-IDF word n-grams (1–2).
- TF-IDF character n-grams (3–5).
- Logistic Regression classification.
- Category-specific detection models.
- Advisory findings that complement deterministic policy checks.

Mandatory deterministic violations cannot be overridden by ML predictions.

**3. Semantic Detection Extension**

The architecture provides an extension interface for future semantic evaluation. An LLM-based judge is not currently implemented in the shipped system.

### Reliability and Data Integrity

VoiceGuard incorporates several mechanisms to ensure reliable processing:

- Idempotency keys to prevent duplicate submissions.
- Background workers with bounded job claiming.
- Expiring leases for recovery from interrupted processing.
- Fencing tokens to prevent stale workers from overwriting newer results.
- SQLite transactions and WAL mode for database consistency.
- Bounded retries and failure tracking.
- Append-only hash-chained audit logs for tamper-evident event history.

Workers process jobs in bounded batches, while evaluation runs outside database write transactions to reduce write contention.

See [docs/DESIGN.md](docs/DESIGN.md) for detailed architecture, invariants, and implementation trade-offs.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core application |
| FastAPI | API foundation |
| SQLite | Persistent storage |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Classification |
| YAML | Policy configuration |
| Pydantic | Data validation |
| Docker | Containerization |
| Pytest | Automated testing |
| Hypothesis | Property-based testing |
| Ruff | Linting and formatting |
| Mypy | Static type checking |

## Setup

**Prerequisites:** Python 3.12

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

Runtime and development dependencies are pinned in `requirements.txt` and `requirements-dev.txt`.

No external service or API key is required.

## Run and Test

Initialize the database:

```bash
python -m voiceguard init-db
```

Generate and process synthetic sample conversations:

```bash
python -m voiceguard run-sample --n 300 --seed 7 --out-dir data/sample
```

Run system checks:

```bash
python -m voiceguard check
```

Run the test suite:

```bash
python -m pytest
```

Run code quality checks:

```bash
ruff check .
ruff format --check .
mypy
```

### Isolated Smoke Run

To isolate a smoke run from an existing database, configure a separate SQLite database path.

Windows PowerShell:

```powershell
$env:VOICEGUARD_DATABASE_URL = "sqlite:///data/sample-smoke.db"
python -m voiceguard run-sample --n 100 --seed 9041 --out-dir data/sample-smoke
```

### Docker

Docker builds the pinned runtime and trains its deterministic model during image creation.

Run the default synthetic sample:

```bash
docker run --rm voiceguard:latest
```

Build and run the test image:

```bash
make test
```

The runtime container runs as a non-root user.

## Evaluation and Benchmarks

The frozen v1 adversarial evaluation artifacts are available in:

[`evaluation-results/frozen-adversarial-v1/`](evaluation-results/frozen-adversarial-v1/)

The evaluation contains 55 synthetic conversations.

### Detection Performance

| Metric | Result |
|---|---:|
| Flagged Precision | 66.67% |
| Flagged Recall | 36.36% |
| F1 Score | 0.4706 |
| False Positive Rate | 27.27% |
| False Negative Rate | 63.64% |
| Evidence Hit Rate | 100% |

The evaluation recorded 12 correctly flagged violating conversations, 6 incorrectly flagged benign conversations, 21 missed violations, and 16 correctly unflagged benign conversations.

Review decisions are counted as flags.

### Runtime Performance

The recorded end-to-end execution time was 21.363 seconds, equivalent to approximately 2.5745 conversations per second.

This measurement includes process startup, model training, database initialization, ingestion, evaluation, and reporting. It should not be interpreted as sustained processing throughput.

Two evaluation examples influenced an earlier detector rule change, so the results do not represent a fully blind holdout evaluation.

The dataset is synthetic text only and has elevated violation prevalence (33 out of 55 conversations). These metrics should not be interpreted as estimates of production performance or real-world safety.

Full evaluation details, hashes, and limitations are available in `report.json`.

### Pipeline Benchmark

Run the separate deterministic synthetic pipeline benchmark:

```powershell
$env:PYTHONPATH = "src"
python scripts/benchmark_pipeline.py --n 200 --seed 48271
```

The benchmark:

- Creates isolated temporary SQLite databases.
- Compares different batch sizes and worker counts.
- Measures pipeline throughput.
- Reports evaluator p50, p95, and p99 latency.
- Measures Python allocation peak using `tracemalloc`.

The recorded benchmark is available at:

[`evaluation-results/performance/benchmark.json`](evaluation-results/performance/benchmark.json)

Results represent one Windows machine and synthetic workloads. They do not model sustained production traffic, audio transcription, network delays, or native-library memory usage.

## Known Limitations

VoiceGuard is currently a text-transcript analysis prototype rather than a complete real-time voice monitoring system.

Current limitations include:

- No direct audio processing or speech-to-text integration.
- Limited multilingual and semantic detection capabilities.
- Rule-based detection remains dependent on policy coverage and wording variations.
- The frozen evaluation missed 21 of 33 violating conversations when review decisions are counted as flags.
- SQLite supports only one active writer at a time.
- Integrity verification scans stored records.
- Current read and integrity paths are not designed for horizontally scalable serving.

Although 100,000 calls per day corresponds to an arithmetic average of approximately 1.16 calls per second, actual capacity depends on traffic bursts, transcript length, retries, auditing, and database contention.

Production deployment would require broader evaluation, independent test datasets, production-scale load testing, and a more scalable persistence architecture.

## Future Improvements

- Improve detection recall using semantic and embedding-based detection.
- Expand multilingual policy coverage.
- Introduce independently labelled evaluation datasets.
- Integrate real-time speech-to-text pipelines.
- Explore PostgreSQL-backed distributed job processing.
- Add production monitoring and observability.
- Improve performance under concurrent workloads.

## License

See [LICENSE](LICENSE) for licensing information.
