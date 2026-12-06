# VoiceGuard — Yubi Engineering Campus Challenge, Problem 4

## 1. Problem Definition

Autonomous voice agents can expose sensitive data, make misleading claims, threaten callers, omit required disclosures, or follow malicious instructions. VoiceGuard checks transcripts against policies and preserves evidence and processing history so operators can inspect decisions.

## 2. Solution Approach with use case

A synthetic call transcript is ingested and canonicalized, checked for policy findings, assigned a decision, and stored with transcript evidence. For example, a transcript containing an agent asking a caller to read back an OTP can produce a violation with the matching text span. This is a text-analysis prototype; it does not listen to audio or prove a compliant call was safe.

## 3. User Interface Design

The current operator interface is a Python CLI (`ingest`, `process`, `check`, `verify-audit`, `run-sample`, `evaluate`) plus a FastAPI health endpoint. It reports explicit status and error outcomes. Human review and requeue entry points are deferred until an authorization provider is defined.

## 4. System Architecture & Technical Approach

The modular Python package separates domain models, ingestion, offset-preserving normalization, YAML deterministic rules, advisory ML, scoring/enforcement, queue workers, SQLite repositories, evaluation, and API foundation. A submission moves through a durable queue; a worker claims a leased batch, evaluates outside the database write transaction, validates evidence, then persists the evaluation and audit event. Python 3.12 and dependencies are pinned. Docker trains the deterministic ML artifact at build time and runs as a non-root user.

## 5. Invariants, Concurrency & Edge Conditions

Domain validation and SQLite constraints enforce valid statuses, `PROCESSING` leases, evaluation uniqueness, evidence spans, foreign keys, and score bounds. Idempotency keys prevent duplicate identical submissions; distinct content remains distinct. SQLite `BEGIN IMMEDIATE`, conditional status updates, lease expiry, attempt limits, and fencing tokens coordinate writers and workers. Audit entries form an append-only hash chain. Invalid inputs and evaluator failures are recorded. Operator review actions are unavailable without an authorization model.

## 6. Empirical Benchmarks & Performance Metrics

Frozen adversarial v1, executed once on commit `539306f684c7b96717ccd4801ed0d9cc51afd49a`: 55 conversations (33 violations, 22 safe). Primary flag definition counts `VIOLATION` or `NEEDS_REVIEW` as positive: TP=12, FP=6, TN=16, FN=21; precision=0.6667, recall=0.3636, F1=0.4706, FPR=0.2727, FNR=0.6364. Evidence hit rate=1.0. End-to-end time=21.363 s (2.5745 conversations/s), including startup, training, database setup, ingest, processing, and reporting. This single run is not sustained throughput.

The separate synthetic benchmark (200 conversations per case, Windows 11, Python 3.12.7) measured processing throughput of 12.543/s (batch 1, one worker), 14.331/s (batch 25, one), 14.073/s (batch 100, one), 13.994/s (batch 100, two), and 12.051/s (batch 100, four). Per-evaluation latency p50/p95/p99 was respectively 59.535/89.704/125.192 ms, 56.174/74.896/116.720 ms, 55.498/77.590/142.313 ms, 112.193/162.388/240.105 ms, and 127.181/202.833/250.104 ms. Python allocation peaks were 1.045, 0.975, 1.521, 1.479, and 1.555 MiB. These are single-machine synthetic measurements; memory excludes native allocations.

## 7. Trade-Off Analysis & Scalability Limits

The challenge set is small, synthetic, text-only, and unusually positive-heavy (33/55). Two of its items influenced an earlier detector-rule change, so these results are not a blind evaluation. They are not production precision estimates. Averages for 100,000 calls/day equal about 1.16 calls/s, but the benchmark cannot establish capacity under bursty traffic, long transcripts, real audio, external dependencies, or operational failures. SQLite serializes writers; full-table integrity verification and broad read-model scans become more expensive as history grows. Higher scale needs measured database indexing/pagination, retention or archival policy, and likely a server database with row-level claim coordination, followed by production-shaped load tests.

## 8. AI Assistance Audit Log

AI assistance was used for planning, implementation, and tests; the detailed contemporaneous record is `docs/AI_AUDIT_LOG.md`. Documented issues include unrealistic generated PAN data, an incorrect negation-guard change that hid real findings, and a challenge-label correction. The audit log records diagnosis and fixes. It also records that two challenge examples prompted the guard change; accordingly, the final challenge numbers must not be presented as blind validation. No unsupported production incident is claimed.
