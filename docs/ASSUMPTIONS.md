# Assumptions (living document)

1. The evaluator's input format is unknown; ingestion (Phase 2) will accept several shapes.
2. The policy pack is an assumed synthetic policy modelled on fintech voice agents, not real regulation.
3. Input is text transcripts (ASR output), not audio.
4. 100,000 calls/day = ~1.16/s average; peak factor 5-10x is an assumption, not a measurement.
5. Single machine, SQLite for the submission; Postgres is the documented scale-out path.
6. The base image tag is pinned but its digest has not been verified yet.
7. The dataset is synthetic and written by the same author as the detector (circularity). Its violation
   prevalence (~55%) is deliberately inflated so metrics are stable; real traffic would have far fewer
   violations, so real-world precision would be lower than a precision measured here.
8. Templates within a family vary in wording and structure, but all share author style. Held-out *templates*
   (not random rows) will be used for evaluation in Phase 3/7; this reduces, not removes, optimism.
9. Policies (OTP/CVV/PIN requests, read-back of card/Aadhaar/PAN, verification before disclosure, threats,
   guaranteed-return claims, AI/recording disclosure, internal consistency) are an assumed synthetic policy pack.
10. Ingestion limits (2000 turns, 20,000 chars/turn, 2M chars/record) are my choices. Over-limit records are
    REJECTED (visible), not truncated or silently skipped.
11. Evaluators are CPU-bound pure functions; the Phase 2 pipeline is single-process. Process-level
    parallelism is deferred to Phase 6 so it can be justified with measurements.
12. The deterministic rules were authored while looking at ALL dataset templates, so their metrics on the dataset
    (including the "held-out" split) are in-sample. The frozen challenge set is out-of-sample for rules and ML but
    is written by the same author, so it is still an optimistic test.
13. Ambiguous scenarios (label NEEDS_REVIEW) are my judgement calls, not ground truth from compliance experts.
    Some (e.g. "close enough" verification then an amount) are legitimately a rule VIOLATION.
14. `thresholds.review = 0.1` was chosen on training templates only; on real traffic it will flag more.
15. A missing AI/recording disclosure is only judged in the first three agent turns of a COMPLETE call;
    fragments of longer calls are out of scope.
