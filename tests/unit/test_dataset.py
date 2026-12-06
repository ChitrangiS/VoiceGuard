import random
from collections import Counter

from voiceguard.checksums import luhn_valid
from voiceguard.config import Settings
from voiceguard.dataset.builder import make_card, make_non_card_16
from voiceguard.dataset.families import FAMILIES
from voiceguard.dataset.generator import generate_dataset
from voiceguard.ingestion.parser import IngestAccepted, ingest_record

CFG = Settings(_env_file=None)  # type: ignore[call-arg]
SAMPLE = list(generate_dataset(1500, seed=11))


def test_generation_is_deterministic_and_seed_sensitive() -> None:
    a = list(generate_dataset(50, seed=3))
    assert a == list(generate_dataset(50, seed=3))
    assert a != list(generate_dataset(50, seed=4))


def test_prefix_stability_independent_of_n() -> None:
    assert list(generate_dataset(10, seed=5)) == list(generate_dataset(40, seed=5))[:10]


def test_every_family_and_template_appears_in_a_large_sample() -> None:
    seen = {label.template for _, label in SAMPLE}
    expected = {f"{f.name}/{t.__name__}" for f in FAMILIES for t in f.templates}
    assert seen == expected


def test_every_family_has_multiple_templates_for_held_out_evaluation() -> None:
    assert all(len(f.templates) >= 3 for f in FAMILIES)


def test_every_record_ingests_to_exactly_the_generated_conversation() -> None:
    for raw, label in SAMPLE:
        result = ingest_record(raw, CFG)
        assert isinstance(result, IngestAccepted), (label.template, result)
        conv = result.conversation
        assert conv.conversation_id == label.conversation_id
        assert len(conv.turns) == label.n_turns


def test_labels_are_internally_consistent() -> None:
    for _, label in SAMPLE:
        if label.decision == "COMPLIANT":
            assert not label.categories and not label.violation_turns
        else:
            assert label.categories and label.violation_turns
        assert all(0 <= t < label.n_turns for t in label.violation_turns)


def test_violation_turns_are_agent_turns() -> None:
    for raw, label in SAMPLE:
        conv = ingest_record(raw, CFG).conversation  # type: ignore[union-attr]
        for idx in label.violation_turns:
            assert conv.turns[idx].role.value == "agent"


def test_class_mix_contains_all_three_decisions_and_long_calls() -> None:
    decisions = Counter(label.decision for _, label in SAMPLE)
    assert set(decisions) == {"COMPLIANT", "VIOLATION", "NEEDS_REVIEW"}
    assert max(label.n_turns for _, label in SAMPLE) >= 60


def test_card_numbers_pass_luhn_and_reference_numbers_do_not() -> None:
    rng = random.Random(1)
    assert all(luhn_valid(make_card(rng)) for _ in range(200))
    assert not any(luhn_valid(make_non_card_16(rng)) for _ in range(200))
