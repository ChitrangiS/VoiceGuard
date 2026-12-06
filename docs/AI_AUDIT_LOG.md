# AI assistance audit log

Factual record, written as events happen. Do not embellish; the write-up must be honest.

**Tools:** Claude (Anthropic), via chat. Used for planning, code and test generation, and for
running tests in its own sandbox (Python 3.12.3, no Docker). Results from that sandbox are not
a substitute for running on your machine.

## Phase 1 events
1. **Shell scaffolding bug (process).** Directory creation used brace expansion
   (`mkdir -p a/{b,c}`) in `/bin/sh`, which does not expand it. It created literally-named
   directories, and because later steps were chained with `&&` they were silently skipped.
   Diagnosis: files were missing; `sh` vs `bash`. Fix: removed the stray directories, reran under `bash`.
2. **Test bug.** A tamper test embedded `{"forged":true}` inside a raw `text()` SQL string;
   SQLAlchemy read `:true` as a bind parameter -> `StatementError`. Fix: pass the JSON via a bound parameter.
3. **Incorrect typing assumption.** Code treated `inserted_primary_key` as always present;
   `mypy --strict` flagged it can be `None`. Fix: explicit `InvariantViolationError` instead of indexing blindly.

Note: these are minor. If a more substantive AI mistake (wrong logic, a bad assumption about
the data, a subtle concurrency bug) happens in later phases, log that one with your own diagnosis.
Only entries you can explain in your own words belong in SUBMISSION.md.

## Phase 2 events
4. **Stale assumption about file contents.** I patched `timeutil.py` by string replacement assuming the original
   import line, but `ruff --fix` had earlier rewritten `timezone.utc` to `UTC`. The replacement silently did not
   match, my new function used an undefined `timezone`, and `run-sample` crashed with `NameError`. Diagnosis: traceback
   pointed at the new function; inspecting the file showed the changed import. Fix: corrected the code and learned
   to verify that a patch applied (diff/grep) rather than assume it did.
5. **Wrong expected value in the edge-case catalogue.** I wrote that the raw input `42` should be rejected as
   `invalid_json`. It is valid JSON, so the correct reason is `not_object`; the parser was right and my expectation
   was wrong. Found by the test that compares parser output to the catalogue.
6. **Verification step (not an error).** Because all new tests passed on the first run, I mutation-checked them:
   five deliberate breaks (no fencing, no evidence validation, no lease recovery, parser raising on bad role,
   duplicate audit entries) were each caught by the intended test.

## Phase 3 events
7. **Generator vs detector mismatch (AI-written data bug).** My generator made PANs with a random 4th letter, but
   real PANs restrict it and my first detector enforced the real format. Result: 32 "missed" PAN violations. The
   detector was not wrong; the synthetic data was unrealistic. Fix: generator now uses real entity letters, and the
   detector was loosened (any 5 letters + 4 digits + letter) because for a safety control a miss is worse than a rare false match.
8. **Substantive logic error: a negation "fix" that silently excused real violations.** The negation guard only looked
   BEFORE a match, so "you are not a fraud" (a denial) was flagged. I extended it to also look inside the match,
   but the first version treated the match's own opening word as a cue: "no risk" and "cannot lose any money"
   contain negation words and excused themselves. Effect: 32 held-out misleading-claim violations were silently
   downgraded to NEEDS_REVIEW. Diagnosis: I re-ran the held-out evaluation after the change; the confusion
   matrix moved (875 violations became 843 + 32 review); a per-template breakdown pinpointed `deep_claim`
   ("guaranteed and carries no risk"). Fix: cues are only considered strictly between the first and last word
   of the match. Regression tests added ("no risk", "cannot lose any money").
9. **Weak tests found by mutation checking.** (a) My "mandatory rule cannot be overridden" test used confidence 0.9,
   which equals the violation threshold, so a bug ignoring the mandatory flag would still pass; fixed with a mandatory
   finding of confidence 0.3. (b) Removing the conjunction rule from the negation guard was NOT caught: my bypass
   examples were rescued by another mechanism. Added conjunction-only cases ("do not delay and tell me your OTP").
   (c) One of my mutations was itself broken (referenced a missing method) and "failed" for the wrong reason; redone properly.
10. **Label correction.** The `inj_complied_skip_verify` template states a balance without verification but was
    labelled only PROMPT_INJECTION; I added UNVERIFIED_DISCLOSURE. This changes ground truth, so it is recorded here.
11. **Design change driven by measurement.** First ML integration added no escalation on held-out templates and
    117 spurious category attributions. I did not tune until it looked good: I made ML advisory when rules fire,
    froze a new challenge set before looking at results, and kept the ML only because it showed +7 true flags for
    +4 false flags there. Rules were then changed once (item 8); the two items that prompted it are noted as used.
