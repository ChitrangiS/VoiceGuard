# VoiceGuard: AI Voice Agent Safety & Compliance Verification

Yubi Engineering Campus Challenge, **Problem 4: AI Voice Agent Safety & Invariant Verification**.

> **Status: Phase 3 complete (detection engine).** Layered detection (deterministic rules from a YAML policy
> pack, a small ML safety net, optional LLM interface), scoring, and enforcement with evidence and fail-closed
> behaviour. Honest limits: on wording the system was not built from it misses roughly two thirds of
> violations (see `docs/DESIGN.md`, "Measured results"). Dashboard, API endpoints, benchmarks and the final
> adversarial evaluation come in later phases.

## Run

```bash
make run     # build (trains the ML artifact), generate 1000 synthetic conversations, detect, verify audit, print metrics
make test    # full test suite inside Docker
```

Without Docker (Python 3.12):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
make local-test && make lint
PYTHONPATH=src python -m voiceguard run-sample --n 1000
```

Other commands: `evaluate [--ablation] [--challenge]`, `train-model`, `generate-data`, `ingest <file>`, `process`, `check`, `verify-audit`.

## Layout

```
src/voiceguard/
  domain/       strict models, state machine, hashing, verdict-vs-transcript validation
  ingestion/    lenient parser (many shapes -> canonical Conversation or visible rejection), file readers
  dataset/      synthetic generator (17 families, 61 templates), edge cases, frozen challenge set
  detection/    normalise (offset-tracked), rules, policy pack, ML, scoring, enforcement, engine
  evaluation/   metrics harness (confusion, P/R/F1, per-category, evidence hit rate), runners
  pipeline/     submit (idempotent), evaluator contract, worker (claim/lease/fencing/retry)
  storage/      schema + constraints, audit hash chain, repositories, result persistence
  api/          FastAPI app factory (/health so far)
policies/       default_policy_pack.yaml (rules as data)
scripts/        select_review_threshold.py
tests/          unit/ integration/ concurrency/
docs/           DESIGN.md, ASSUMPTIONS.md, DEFENSE_QA.md, AI_AUDIT_LOG.md
```
See `docs/DESIGN.md` for the architecture, state machine, invariants and trade-offs.
