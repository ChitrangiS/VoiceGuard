from hypothesis import given
from hypothesis import strategies as st
from tests.helpers import make_conversation

from voiceguard.domain.enums import Role
from voiceguard.domain.hashing import (
    content_hash,
    idempotency_key,
    raw_content_hash,
    raw_idempotency_key,
)
from voiceguard.domain.models import Conversation, Turn


def test_hash_is_deterministic_and_ignores_metadata() -> None:
    a = make_conversation()
    b = Conversation(conversation_id="c1", turns=a.turns, metadata={"trace": "xyz"})
    assert content_hash(a) == content_hash(b)


def test_content_and_role_changes_alter_hash() -> None:
    base = make_conversation(texts=("hello", "hi"))
    assert content_hash(base) != content_hash(make_conversation(texts=("hello", "hi!")))
    swapped = Conversation(
        conversation_id="c1",
        turns=[
            Turn(index=0, role=Role.CUSTOMER, text="hello"),
            Turn(index=1, role=Role.AGENT, text="hi"),
        ],
    )
    assert content_hash(base) != content_hash(swapped)


def test_key_depends_on_id_content_and_ruleset() -> None:
    d = content_hash(make_conversation())
    base = idempotency_key("c1", d, "1")
    assert base == idempotency_key("c1", d, "1")
    assert base != idempotency_key("c2", d, "1")
    assert base != idempotency_key("c1", d, "2")


def test_raw_and_parsed_keys_are_domain_separated() -> None:
    assert raw_idempotency_key(raw_content_hash("x"), "1") != idempotency_key(
        "x", raw_content_hash("x"), "1"
    )


@given(st.lists(st.text(max_size=50), min_size=1, max_size=10))
def test_hash_survives_serialisation_round_trip(texts: list[str]) -> None:
    conv = make_conversation(texts=tuple(texts))
    restored = Conversation.model_validate_json(conv.model_dump_json())
    assert content_hash(restored) == content_hash(conv)
