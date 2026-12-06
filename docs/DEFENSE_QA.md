# Likely defense questions (Phase 1 scope)

**Why SQLite?** At ~1.2 conversations/s average the write load is trivial, and it keeps the build
reproducible and fast. WAL gives concurrent readers; `BEGIN IMMEDIATE` serialises writers. At 10x
the audit-chain tail and single-writer lock become the bottleneck -> Postgres.

**How do you prevent duplicate audit records?** The idempotency key (conversation id + content
hash + ruleset version) is UNIQUE. A duplicate insert hits a savepoint rollback, bumps a counter,
and writes no audit entry. Tested with 24 concurrent identical submissions -> 1 record.

**Why a hash chain if you already have triggers?** Triggers stop normal SQL; the chain detects a
privileged actor who bypasses them (test drops the trigger, edits a row, verification fails).

**Why optimistic concurrency?** No lock is held while a worker evaluates. Conditional UPDATE means
the losing worker learns it lost and does not process the job.

**What if a worker dies mid-job?** The row stays PROCESSING; the lease/recovery logic (Phase 2)
returns it to PENDING. The state change and audit entry are in one transaction, so there are no
half-recorded transitions (tested).

**Why not Redis/Kafka?** No requirement they would meet that a DB-backed queue does not at this scale.

**What are the limits?** Single writer, global audit chain, no Postgres yet, Docker build not yet
verified on a clean machine.


# Phase 2 additions

**Why reject over-limit records instead of truncating?** Truncation could cut off the one turn that
contains the violation and produce a confident false negative. A visible REJECTED record can be
investigated; a silently shortened one cannot. The cost: very long calls are not audited until limits are raised.

**How does a malformed record not crash a batch?** `ingest_record` is total (Hypothesis-tested on arbitrary
JSON/text/bytes) and rejected records are persisted. Evaluator crashes are caught per conversation and recorded;
persistence uses a SAVEPOINT per item.

**What is the fencing token and why do you need it?** Leases alone are not enough: a slow worker can wake up
after its job was re-assigned and write a stale result. The attempt number captured at claim time must match
on write, so the stale worker's UPDATE matches zero rows. Test: worker A sleeps past a 1 s lease, B finishes
the job, A's late write is refused and exactly one evaluation exists.

**Why evaluate outside the transaction?** SQLite allows one writer. Holding the write lock during model
inference would serialise all workers; claiming and persisting are short, evaluation is not.

**Why generate data with per-conversation RNGs?** Reproducibility and prefix stability: the same seed always
yields the same conversations regardless of n, so results are comparable across runs.

**Is the dataset biased?** Yes: synthetic, one author, inflated violation prevalence. Mitigations: multiple
templates per family, template-held-out evaluation, adversarial and false-positive families. It is not proof of
real-world accuracy and the write-up must say so.

**Why did `make run` say "placeholder"?** Because detection does not exist before Phase 3. It would be misleading
to show a pipeline summary that implies safety results.


# Phase 3 additions

**Why layered rules + ML instead of one LLM call per conversation?** Rules are deterministic, auditable and
cost nothing at 100k calls/day; an LLM can be wrong, slow, expensive and unavailable in the evaluation
environment. So the mandatory checks are rules, and any probabilistic layer can only add. The LLM slot exists as an
interface for exactly the case the measurements show we need (semantic generalisation) but is never trusted to decide.

**How do you stop an ML score overriding a safety rule?** Enforcement is the only decision point: a mandatory
deterministic finding always yields VIOLATION. A Hypothesis property test feeds arbitrary ML/LLM candidates
alongside a mandatory finding of confidence 0.3 and asserts VIOLATION. Mutation check: removing the
mandatory flag from the decision makes that test fail.

**How do you decide VIOLATION vs NEEDS_REVIEW?** Mandatory => VIOLATION. Non-mandatory: >= 0.9 VIOLATION,
>= 0.1 NEEDS_REVIEW, else dropped. Uncertainty is escalated to a human, not guessed.

**Is the ML layer worth it?** I measured instead of assuming. First attempt: no extra escalation on held-out
templates and 117 spurious category attributions, so I made it advisory-only when rules fire. Then a frozen
challenge set of new wording: rules alone flag 5/33 violations, with ML 12/33, at +4 false review flags. It stays,
but it is a modest net, not a generalisation solution. If asked to remove it: one line in `build_evaluator`.

**Why 0.1 for the review threshold?** Calibration did not transfer to unseen templates (under-confident at
0.5). Template-grouped cross-validation on training templates only: 0.1 maximises recall with no false
positives on normal turns. `scripts/select_review_threshold.py` reproduces it. It is a measured choice on synthetic data.

**How is "I will never ask for your OTP" handled but "do not worry and read me the OTP" caught?** A negation
cue only excuses a match it directly governs: same sentence, <= 3 words, no comma/conjunction, and not "never
mind"/"do not hesitate". Tests include both directions and a mutation check that fails when the conjunction rule is removed.

**What happens if a rule crashes?** The conversation is recorded FAILED, never COMPLIANT (fail closed). Test:
a rule that raises -> 5 FAILED, 0 evaluations, errors recorded.

**How would you add a rule live?** Add an entry to the YAML pack, e.g. a `phrase` rule with category, severity,
patterns and `negation_guard: true`. The pack is validated on load, the ruleset version changes (hash of the
pack), and old results stay distinct. No code change for phrase-type rules.

**What are the biggest weaknesses?** Wording coverage: on new wording about two thirds of violations are
missed even with ML. Also synonym-sensitive disclosure checks, ~10% Verhoeff false-pass on random 12-digit numbers,
and contradiction rules that cannot understand legitimate changes. All measured or documented, none hidden.

**How do you know evidence is real?** Normalisation tracks original offsets; Evidence is built from original
text; `validate_verdict_against_conversation` re-checks every snippet before persisting; a fabricated snippet makes
the submission FAILED.
