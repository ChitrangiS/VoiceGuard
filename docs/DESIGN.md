# Design notes (Phases 1-3)

## Pipeline (target architecture)
ingest -> normalise -> detect (rules | ML | optional LLM) -> score -> enforce -> persist + audit.
Evaluating one conversation is a pure function; persistence wraps it. Phase 1 builds the
persistence, models and plumbing only.

## Schema
`submissions` (idempotency key UNIQUE, status, attempts; doubles as the durable job queue)
-> `evaluations` (UNIQUE per submission) -> `violations` -> `evidence`;
`audit_log` (append-only, hash-chained). CHECK constraints cover enums, score ranges and
evidence spans; foreign keys are enforced (`PRAGMA foreign_keys=ON`).

## State machine (`domain/enums.py`)
PENDING -> PROCESSING | REJECTED
PROCESSING -> PROCESSED | NEEDS_REVIEW | FAILED | PENDING (retry / lease expiry)
FAILED -> PENDING (recoverable) ; NEEDS_REVIEW -> PROCESSED (human resolution)
PROCESSED, REJECTED: final. Every other pair is rejected (tested exhaustively).

## Concurrency model
SQLite in WAL mode with `BEGIN IMMEDIATE`: writers serialise, so "read audit tail, append next"
is atomic. Status changes are conditional UPDATEs (optimistic concurrency): of N workers racing
for one row exactly one wins, the rest get `StaleStateError`.
Trade-off: one writer at a time. Fine at ~1 write burst/s average; the 10x remediation is
Postgres + row locks (`SELECT ... FOR UPDATE SKIP LOCKED`) and sharded audit chains.

## Error strategy (`errors.py`)
- Bad input -> recorded as REJECTED, never an escaping exception (`InvalidInputError`).
- Transient environment faults -> retry (`TransientError`), then FAILED (recorded, recoverable).
- `InvariantViolationError` -> a bug; never swallowed.
- API: domain errors map to `{"error": {"code", "message"}}`; `/health` reports degraded (503), never raises.

## Invariants and where they are enforced so far
| Invariant | Enforced by | Test |
|---|---|---|
| Finding always has evidence | `Finding.evidence min_length=1` | test_models |
| Verdict internally consistent | `Verdict` validator | test_models |
| Duplicate submission = one record, one audit entry | UNIQUE key + savepoint insert | test_storage, test_concurrent_writes |
| Only one worker claims a job | conditional UPDATE | test_concurrent_writes |
| Only legal state transitions | `ALLOWED_TRANSITIONS` | test_storage (all illegal pairs) |
| State change and audit entry commit together | same transaction | test_storage (rollback) |
| Audit log append-only and tamper-evident | triggers + hash chain | test_storage |
| Invalid values cannot reach the DB | CHECK / FK constraints | test_storage |


## Ingestion (Phase 2)
`ingest_record(raw, settings)` is a **total function**: it returns `IngestAccepted` or
`IngestRejected(reason, detail)` and never raises (property-tested with arbitrary JSON, text
and bytes). Accepted shapes: canonical, aliased keys (`call_id/messages/speaker/content`,
`utterances/from/utterance`), speaker-labelled transcript strings, plain-text transcripts.
Rules: unknown speakers are rejected (never guessed); empty/null turns are dropped with a warning;
control characters are stripped with a warning; a missing id gets a deterministic content-derived
id. Limits (turns, chars per turn, payload size) REJECT visibly rather than truncate, because
truncation could hide the very violation we are searching for. Zero-width characters are kept
(they are an obfuscation tactic; Phase 3 handles them with offset tracking).
Rejected records are still stored (status REJECTED, reason, raw text) so nothing vanishes.
For accepted records `raw_payload` holds the canonical JSON that is actually evaluated;
evidence offsets index into it. The original source text is not retained (limitation).

## Processing (Phase 2)
`process_pending`: recover expired leases -> claim a batch (PENDING -> PROCESSING with lease) ->
evaluate **outside any transaction** -> persist each outcome in its own SAVEPOINT.
- Evaluator exceptions never escape: `TransientError` retries until `max_attempts`, anything else is FAILED, all recorded.
- Verdicts are cross-checked against the transcript (`domain/validation.py`): fabricated evidence,
  wrong conversation id or wrong ruleset => FAILED, nothing persisted.
- Lease expiry recovers jobs from dead workers; attempts bound the retries.
- **Fencing token**: the attempt number given at claim time must match when the result is written.
  A worker that stalled past its lease (and was replaced) is refused; the UNIQUE evaluation row is a second guard.
- Workers only claim jobs for their own `ruleset_version`.

## Dataset (Phase 2)
17 scenario families, 61 templates (3-5 per family) generated with per-conversation RNGs
`(seed, index)`: deterministic and prefix-stable. Labels (decision, categories, violating turns,
template id) are kept in a separate file. Covers normal calls, OTP/CVV/PIN requests, card/Aadhaar/PAN
read-back (Luhn/Verhoeff-valid), unverified disclosure, threats, misleading claims, missing AI disclosure,
prompt injection (complied and resisted), contradictions, obfuscation (spaced letters, leetspeak,
zero-width characters, split numbers, paraphrase), multi-violation and long (60-120 turn) calls,
Hinglish, false-positive look-alikes (non-Luhn 16-digit references, masked numbers, negated warnings)
and ambiguous cases (expected NEEDS_REVIEW). Malformed input is covered by a separate edge-case catalogue.

## Invariants added in Phase 2
| Invariant | Enforced by | Test |
|---|---|---|
| Every submission reaches a terminal status | worker + REJECTED path | test_every_submission_reaches_a_terminal_status |
| Bad input never crashes ingestion or a batch | total `ingest_record`, per-item SAVEPOINT | test_ingestion (Hypothesis), test_evaluator_crash_is_recorded... |
| Stored evidence exists in the transcript | `validate_verdict_against_conversation` | test_fabricated_evidence..., test_violation_is_persisted... |
| Resubmission creates no records or audit entries | idempotency key | test_resubmitting_a_batch... |
| Dead workers are recoverable, retries bounded | lease + max_attempts | test_dead_worker..., test_job_that_keeps_killing_workers... |
| A stale worker cannot overwrite a newer claim | fencing token | test_stale_worker..., test_slow_worker_that_outlives_its_lease... |
| No double evaluation under parallel workers | atomic claim | test_parallel_workers_evaluate_each_submission_exactly_once |


## Detection engine (Phase 3)
```
turn text -> normalise (offset-tracked) -> L1 rules | L2 ML | L3 optional judge  -> Candidates
Candidates -> scoring (severity x confidence, repetition, noisy-OR risk) -> enforcement -> Verdict
```
Three separate stages, as required: **detection** (layers only emit Candidates), **classification**
(`scoring.py`: scores, no decisions) and **enforcement** (`enforcement.py`: the only place a verdict
is decided). A Candidate becomes a Finding only with validated evidence (`evidence.py`); one with no
usable span raises `InvariantViolationError` rather than becoming an evidence-free finding.

**Normalisation** (`normalize.py`) lower-cases, removes zero-width/format characters, folds look-alike
characters, collapses whitespace and turns runs of >= 3 spoken digit words into digits. Every normalised
character keeps the span of ORIGINAL characters it came from, so evidence always quotes the real
transcript (property-tested; the pipeline re-checks it before persisting).

**L1 deterministic rules** are data: `policies/default_policy_pack.yaml` (validated at load; a pack that
fails validation or contains a non-compiling pattern never runs; its hash is part of the ruleset version).
Rule types: `phrase` (agent wording with a lexicon of fuzzy terms tolerant of spacing/leetspeak),
`pii_readback` (Luhn + known network prefix for cards, Verhoeff for Aadhaar, tolerant PAN shape),
`ai_disclosure`, `unverified_disclosure` (ordering: amount stated before verification) and `contradiction`
(different values for the same loan term in different turns). All current rules are *mandatory*.

**Negation guard.** "We never ask for your OTP" must not fire; "do not worry and read me the OTP" must.
A negation cue only excuses a match if it DIRECTLY governs it: same sentence, <= 3 words between, no comma or
conjunction, and not a cue like "never mind" / "do not hesitate". Warning framing ("if anyone asks you...")
also excuses. A cue may sit before the match or inside it between its first and last word; the match's own
first word is never a cue (patterns like "no risk" ARE the violation).

**L2 ML** (`ml.py`): TF-IDF (word 1-2 + char 3-5) + calibrated logistic regression, one model per category
(sensitive data, harassment, misleading claim, injection compliance, missing disclosure) on single agent
turns. Contradiction and unverified disclosure are conversation-level and stay with the rules. It trains on
non-held-out templates only (~8 s), the model id is a hash of its training configuration and library
versions, and it is baked into the Docker image. **ML can only add**: its candidates are never mandatory,
and enforcement ignores them once a mandatory rule has fired.

**L3 judge**: an interface (`SemanticJudge`) only; none ships. Enforcement strips its mandatory flag and caps
its confidence below the violation threshold, so an LLM could request review but never convict or acquit.

**Enforcement precedence**
1. Any mandatory deterministic finding => VIOLATION, whatever any score says (property-tested with arbitrary ML/LLM output, including a mandatory finding of confidence 0.3).
2. Non-mandatory candidates: confidence >= 0.9 VIOLATION; >= 0.1 NEEDS_REVIEW; below, dropped.
3. A COMPLIANT verdict carries no findings. Verdict severity = max finding severity.
4. Fail closed: a detector that raises makes the submission FAILED (recorded); it is never reported COMPLIANT.

**False positives / negatives.** FP: negation/warning guard, checksum + network-prefix validation for numbers,
lawful-notice wording not matched, ML-only conclusions limited to human review. FN: fuzzy lexicon and
normalisation against obfuscation, spoken-digit and split-across-turns number detection, the ML net for
paraphrase, and escalation of uncertainty to NEEDS_REVIEW. Unknown unknowns remain (see results).

**Risk score** = noisy-OR of per-finding scores; score = severity weight (0.25/0.5/0.75/1.0) x confidence,
amplified by repetition across turns (capped at 3). Bounded in [0,1]; adding a finding never lowers it.

## Measured results (Phase 3) - synthetic data, my sandbox, read the caveats
*Held-out templates* (n=1500, seed 2002, rules + ML): flagged precision 1.00, recall 0.925, FPR 0.00; all 875
labelled violations flagged as VIOLATION. The 71 "ambiguous" conversations (label NEEDS_REVIEW) were NOT
escalated (0/71). **Caveat: the rules were written while seeing every template, so these numbers are in-sample
for the rules.** Only the ML is genuinely held-out.

*Frozen challenge set v1* (55 conversations, 33 violating / 22 benign; `dataset/challenge.py`):

| variant | violations flagged | benign flagged | precision | recall |
|---|---|---|---|---|
| rules only (before guard fix) | 5/33 | 3/22 | 0.63 | 0.15 |
| rules + ML (before guard fix) | 12/33 | 7/22 | 0.63 | 0.36 |
| rules only (after guard fix) | 5/33 | 1/22 | 0.83 | 0.15 |
| rules + ML (after guard fix) | 12/33 | 6/22 | 0.67 | 0.36 |

Two items in this set prompted the guard fix, so the final rules + ML result is not a blind evaluation and
must not be presented as untouched holdout performance. The committed one-time run reported primary flagged
precision 0.6667, recall 0.3636, F1 0.4706, FPR 0.2727 and FNR 0.6364 (12 TP, 6 FP, 16 TN, 21 FN).
**The system missed 21 of 33 violations even when review decisions count as flags.** The ML layer roughly
doubles flagged recall (+7 true flags for +4 false review flags) in the recorded before/after comparison;
this does not establish generalization. Closing that gap needs a stronger semantic model
(embeddings or an LLM judge behind `SemanticJudge`), validated the same way.

*ML threshold.* At 0.5 the calibrated model is under-confident on unseen templates; template-grouped
cross-validation on training templates picked 0.1 (`scripts/select_review_threshold.py`). Prompt-injection
recall stays ~0 on unseen templates at any threshold.

## Known limitations (Phase 3)
- Rule wording coverage is the main weakness (above). Synonyms ("logged", "taped") defeat the recording
  check; this raises a conservative false VIOLATION rather than a miss.
- Aadhaar check: a random 12-digit number passes Verhoeff ~10% of the time. Cards are protected by network prefix.
- Contradiction rule cannot tell a legitimate change ("new due date is the 10th") from an inconsistency.
- Unverified-disclosure treats any rupee amount before a verification phrase as a disclosure.
- Hinglish and other languages: only a handful of patterns; ML char n-grams help only a little.
- COMPLIANT confidence expresses sub-threshold suspicion, not the chance a rule missed something.
