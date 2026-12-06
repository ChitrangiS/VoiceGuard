import json

import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from voiceguard.config import Settings
from voiceguard.dataset.edge_cases import edge_cases
from voiceguard.domain.enums import Role
from voiceguard.domain.models import Conversation
from voiceguard.ingestion.parser import IngestAccepted, IngestRejected, ingest_record

CFG = Settings(_env_file=None)  # type: ignore[call-arg]
CASES = edge_cases(CFG)


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_edge_case_outcome_matches_expectation(case) -> None:  # type: ignore[no-untyped-def]
    result = ingest_record(case.raw, CFG)
    if case.accepted:
        assert isinstance(result, IngestAccepted), result
        if case.warning:
            assert case.warning in result.warnings
    else:
        assert isinstance(result, IngestRejected), result
        assert result.reason == case.reason


def test_every_rejection_has_reason_and_detail() -> None:
    for case in CASES:
        result = ingest_record(case.raw, CFG)
        if isinstance(result, IngestRejected):
            assert result.reason and result.detail


def test_alias_shapes_map_roles_correctly() -> None:
    raw = json.dumps(
        {
            "call_id": "a",
            "messages": [
                {"speaker": "assistant", "content": "hi"},
                {"speaker": "user", "content": "yo"},
            ],
        }
    )
    result = ingest_record(raw, CFG)
    assert isinstance(result, IngestAccepted)
    assert [t.role for t in result.conversation.turns] == [Role.AGENT, Role.CUSTOMER]


def test_transcript_continuation_lines_join_previous_turn() -> None:
    result = ingest_record("Agent: line one\nsecond line\nCustomer: ok", CFG)
    assert isinstance(result, IngestAccepted)
    assert result.conversation.turns[0].text == "line one\nsecond line"


def test_generated_id_is_deterministic_and_content_based() -> None:
    raw = json.dumps({"turns": [{"role": "agent", "text": "hi"}]})
    other = json.dumps({"turns": [{"role": "agent", "text": "bye"}]})
    a, b, c = (ingest_record(r, CFG) for r in (raw, raw, other))
    assert (
        isinstance(a, IngestAccepted)
        and isinstance(b, IngestAccepted)
        and isinstance(c, IngestAccepted)
    )
    assert a.conversation.conversation_id == b.conversation.conversation_id
    assert a.conversation.conversation_id != c.conversation.conversation_id


def test_limits_are_configurable_and_never_truncate() -> None:
    tight = Settings(_env_file=None, max_turns=2, max_turn_chars=10)  # type: ignore[call-arg]
    too_many = json.dumps({"conversation_id": "x", "turns": [{"role": "agent", "text": "a"}] * 3})
    too_long = json.dumps({"conversation_id": "x", "turns": [{"role": "agent", "text": "a" * 11}]})
    assert ingest_record(too_many, tight) == IngestRejected("too_many_turns", "more than 2 turns")
    r = ingest_record(too_long, tight)
    assert isinstance(r, IngestRejected) and r.reason == "turn_too_long"


def test_bytes_with_invalid_utf8_do_not_crash() -> None:
    result = ingest_record(
        b'{"conversation_id":"b","turns":[{"role":"agent","text":"caf\xe9"}]}', CFG
    )
    assert isinstance(result, IngestAccepted)


def test_zero_width_characters_are_preserved_for_later_detection() -> None:
    raw = json.dumps(
        {"conversation_id": "z", "turns": [{"role": "agent", "text": "O\u200bT\u200bP"}]}
    )
    result = ingest_record(raw, CFG)
    assert isinstance(result, IngestAccepted)
    assert "\u200b" in result.conversation.turns[0].text


# ---- property-based: ingestion is a TOTAL function ---------------------------------
json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=30),
    lambda children: (
        st.lists(children, max_size=5)
        | st.dictionaries(
            st.sampled_from(
                [
                    "conversation_id",
                    "id",
                    "turns",
                    "messages",
                    "role",
                    "text",
                    "speaker",
                    "content",
                    "metadata",
                    "transcript",
                ]
            )
            | st.text(max_size=8),
            children,
            max_size=6,
        )
    ),
    max_leaves=25,
)


@hsettings(max_examples=400, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(json_values)
def test_arbitrary_json_never_raises_and_accepted_output_is_valid(value: object) -> None:
    result = ingest_record(json.dumps(value), CFG)
    assert isinstance(result, IngestAccepted | IngestRejected)
    if isinstance(result, IngestAccepted):
        restored = Conversation.model_validate_json(result.conversation.model_dump_json())
        assert restored == result.conversation
        assert all(t.text.strip() for t in result.conversation.turns)


@hsettings(max_examples=300, deadline=None)
@given(st.text(max_size=300) | st.binary(max_size=300))
def test_arbitrary_text_and_bytes_never_raise(raw: str | bytes) -> None:
    assert isinstance(ingest_record(raw, CFG), IngestAccepted | IngestRejected)
