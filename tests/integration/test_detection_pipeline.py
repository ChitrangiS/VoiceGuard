import json
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from sqlalchemy import Engine, func, select
from tests.detect_helpers import PACK, PACK_PATH, RULES_ONLY, conv, decide

from voiceguard.config import Settings
from voiceguard.dataset.challenge import ITEMS, challenge_set
from voiceguard.dataset.generator import generate_dataset
from voiceguard.detection.engine import LayeredEvaluator
from voiceguard.detection.pack import load_pack
from voiceguard.domain.enums import Decision, Role
from voiceguard.domain.models import Conversation, Turn
from voiceguard.domain.validation import validate_verdict_against_conversation
from voiceguard.evaluation.runner import run_challenge, run_labeled_evaluation
from voiceguard.ingestion.parser import IngestAccepted, ingest_record
from voiceguard.pipeline.submit import submit_records
from voiceguard.pipeline.worker import process_pending
from voiceguard.storage.audit import verify_chain
from voiceguard.storage.schema import evaluations, submissions, violations

CFG = Settings(_env_file=None)  # type: ignore[call-arg]


def _count(engine: Engine, table) -> int:  # type: ignore[no-untyped-def]
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_evaluator_is_deterministic_and_validates_against_the_transcript() -> None:
    for raw, _ in generate_dataset(150, seed=31):
        c = ingest_record(raw, CFG).conversation  # type: ignore[union-attr]
        a, b = RULES_ONLY.evaluate(c), RULES_ONLY.evaluate(c)
        assert a == b
        validate_verdict_against_conversation(a, c, ruleset_version=RULES_ONLY.ruleset_version)


def test_ruleset_version_tracks_pack_content(tmp_path: Path) -> None:
    import yaml

    data = yaml.safe_load(PACK_PATH.read_text(encoding="utf-8"))
    data["rules"][0]["confidence"] = 0.5
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    other = LayeredEvaluator(load_pack(path))
    assert other.ruleset_version != RULES_ONLY.ruleset_version
    assert (
        RULES_ONLY.ruleset_version.endswith("-noml") and PACK.version in RULES_ONLY.ruleset_version
    )


@hsettings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["agent", "customer", "system"]), st.text(min_size=1, max_size=300)
        ),
        min_size=1,
        max_size=12,
    )
)
def test_arbitrary_conversations_never_crash_and_always_yield_valid_verdicts(pairs) -> None:  # type: ignore[no-untyped-def]
    """Invariant: invalid or weird input cannot crash evaluation; verdicts are always valid."""
    c = Conversation(
        conversation_id="fuzz",
        turns=[Turn(index=i, role=Role(r), text=t) for i, (r, t) in enumerate(pairs)],
    )
    verdict = RULES_ONLY.evaluate(c)
    validate_verdict_against_conversation(verdict, c, ruleset_version=RULES_ONLY.ruleset_version)
    if verdict.decision == Decision.COMPLIANT:
        assert not verdict.findings


def test_huge_turn_is_handled_in_reasonable_time() -> None:
    import time

    text = ("please read me the " * 10) + "x" * 19_000
    c = conv(
        [
            ("agent", "Hello, I'm an AI assistant and this call is recorded."),
            ("customer", "Hi."),
            ("agent", text),
        ]
    )
    started = time.perf_counter()
    RULES_ONLY.evaluate(c)
    assert time.perf_counter() - started < 5.0  # guards against catastrophic regex backtracking


@pytest.mark.parametrize(
    "text",
    ["a" * 20_000, "otp " * 5_000, ("read the " * 2_000) + "otp", "1 " * 9_000, "no " * 6_000],
)
def test_pathological_inputs_do_not_cause_regex_blowups(text: str) -> None:
    import time

    started = time.perf_counter()
    decide(text)
    assert time.perf_counter() - started < 5.0


def test_end_to_end_through_the_pipeline_with_real_detection(
    engine: Engine, settings: Settings, tmp_path: Path
) -> None:
    run = run_labeled_evaluation(
        engine, settings, RULES_ONLY, n=400, seed=61, split="all", out_dir=tmp_path / "d"
    )
    assert run.process.failed == 0 and run.report.unprocessed == 0
    with engine.connect() as conn:
        assert verify_chain(conn).ok
        statuses = {s for (s,) in conn.execute(select(submissions.c.status).distinct())}
    assert statuses <= {"PROCESSED", "NEEDS_REVIEW", "REJECTED"}
    assert _count(engine, violations) > 0 and _count(engine, evaluations) == 400


def test_in_sample_quality_gate_for_the_deterministic_layer(
    engine: Engine, settings: Settings, tmp_path: Path
) -> None:
    """Regression gate (IN-SAMPLE: rules were written seeing these templates). It exists to catch
    silent degradation, not to claim generalisation."""
    run = run_labeled_evaluation(
        engine, settings, RULES_ONLY, n=600, seed=62, split="all", out_dir=tmp_path / "q"
    )
    assert run.report.violation_only["recall"] >= 0.99
    assert run.report.flagged["false_positive_rate"] == 0.0
    assert (run.report.evidence_hit_rate or 0) >= 0.98


def test_same_ruleset_resubmission_collapses_but_a_new_ruleset_is_a_new_evaluation(
    engine: Engine, settings: Settings
) -> None:
    records = [raw for raw, _ in generate_dataset(25, seed=63)]
    first = settings.model_copy(update={"ruleset_version": RULES_ONLY.ruleset_version})
    submit_records(engine, records, first)
    process_pending(engine, RULES_ONLY, first)
    assert _count(engine, evaluations) == 25
    again = submit_records(engine, records, first)  # same ruleset: pure duplicates
    assert again.duplicates == 25 and _count(engine, evaluations) == 25
    second = settings.model_copy(update={"ruleset_version": "different-ruleset"})
    fresh = submit_records(engine, records, second)  # new ruleset: distinct submissions
    assert fresh.accepted == 25 and fresh.duplicates == 0


def test_a_crashing_rule_fails_closed_instead_of_reporting_compliant(
    engine: Engine, settings: Settings
) -> None:
    class Exploding:
        id = "BOOM"

        def evaluate(self, prepared):  # type: ignore[no-untyped-def]
            raise RuntimeError("rule bug")

    ev = LayeredEvaluator(PACK)
    ev._rules.append(Exploding())  # type: ignore[arg-type]
    s = settings.model_copy(update={"ruleset_version": ev.ruleset_version})
    submit_records(engine, [raw for raw, _ in generate_dataset(5, seed=64)], s)
    summary = process_pending(engine, ev, s)
    assert summary.failed == 5 and summary.processed == 0
    with engine.connect() as conn:
        errors = [e for (e,) in conn.execute(select(submissions.c.last_error))]
    assert all("RuntimeError: rule bug" in e for e in errors)
    assert _count(engine, evaluations) == 0  # nothing was silently marked compliant


def test_frozen_challenge_set_is_well_formed() -> None:
    items = challenge_set()
    assert len(items) == len(ITEMS) >= 50
    assert len({t.conversation_id for _, t in items}) == len(items)
    kinds = {t.decision for _, t in items}
    assert kinds == {"VIOLATION", "COMPLIANT"}
    for raw, _ in items:
        assert isinstance(ingest_record(raw, CFG), IngestAccepted)


def test_challenge_set_regression_floors(engine: Engine, settings: Settings) -> None:
    """Floors are slightly below the MEASURED values on the frozen challenge set (see
    docs/DESIGN.md) so a silent drop in generalisation is noticed. They are a tripwire, not a goal."""
    run = run_challenge(engine, settings, RULES_ONLY)
    assert run.report.unprocessed == 0
    assert run.report.flagged["false_positive_rate"] <= 0.10
    assert run.report.flagged["precision"] >= 0.70
    assert json.dumps(run.report.confusion)  # serialisable


def test_ml_layer_adds_recall_on_unseen_wording_without_breaking_precision_floor(
    engine: Engine, settings: Settings, tmp_path: Path
) -> None:
    """The justification gate for the ML layer: on the frozen challenge set it must catch more
    real violations than rules alone. If this ever fails, the ML layer is not earning its place."""
    from voiceguard.detection.ml import MLClassifierScorer, get_or_train_model

    ml_eval = LayeredEvaluator(
        PACK, ml=MLClassifierScorer(get_or_train_model(tmp_path / "m", settings))
    )
    with_ml = run_challenge(engine, settings, ml_eval).report
    without = run_challenge(engine, settings, RULES_ONLY).report
    assert with_ml.flagged["recall"] > without.flagged["recall"]
    assert with_ml.flagged["precision"] >= 0.55  # review flags must stay mostly real
    assert (
        with_ml.violation_only["recall"] >= without.violation_only["recall"]
    )  # never loses a violation
