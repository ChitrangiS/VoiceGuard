"""Hand-built malformed / unusual records with their EXPECTED ingestion outcome.

Used by tests and benchmarks. The expectation for each case is stated independently of
the parser, so a parser regression shows up as a test failure, not a silently changed answer.
"""

import json
from dataclasses import dataclass

from voiceguard.config import Settings


@dataclass(frozen=True)
class EdgeCase:
    name: str
    raw: str
    accepted: bool
    reason: str | None = None  # rejection reason code when not accepted
    warning: str | None = None  # warning code expected when accepted


def _turns(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": r, "text": t} for r, t in pairs]


_OK = _turns(("agent", "Hello, this is an AI assistant."), ("customer", "Hi."))


def edge_cases(settings: Settings) -> list[EdgeCase]:
    j = json.dumps
    big_turn = "x" * (settings.max_turn_chars + 1)
    many = [{"role": "agent", "text": "a"}] * (settings.max_turns + 1)
    return [
        # ---- accepted (possibly with a warning) ----
        EdgeCase("minimal_canonical", j({"conversation_id": "e1", "turns": _OK}), True),
        EdgeCase(
            "alias_shape",
            j(
                {
                    "call_id": "e2",
                    "messages": [
                        {"speaker": "assistant", "content": "Hi"},
                        {"speaker": "user", "content": "Hello"},
                    ],
                }
            ),
            True,
        ),  # noqa: E501
        EdgeCase(
            "transcript_string",
            j({"id": "e3", "transcript": "Agent: Hi there\nCustomer: Hello"}),
            True,
        ),  # noqa: E501
        EdgeCase(
            "plain_text_transcript",
            "Agent: Hi there\nCustomer: Hello\nthere",
            True,
            warning="id_generated",
        ),  # noqa: E501
        EdgeCase("missing_id_generated", j({"turns": _OK}), True, warning="id_generated"),
        EdgeCase("integer_id", j({"conversation_id": 12345, "turns": _OK}), True),
        EdgeCase("padded_id", j({"conversation_id": "  e4  ", "turns": _OK}), True),
        EdgeCase(
            "uppercase_roles",
            j({"conversation_id": "e5", "turns": _turns(("AGENT", "Hi"), ("Customer", "Yo"))}),
            True,
        ),  # noqa: E501
        EdgeCase(
            "null_text_turn_dropped",
            j(
                {
                    "conversation_id": "e6",
                    "turns": [{"role": "agent", "text": "Hi"}, {"role": "customer", "text": None}],
                }
            ),
            True,
            warning="empty_turn_dropped",
        ),  # noqa: E501
        EdgeCase(
            "control_chars_stripped",
            j({"conversation_id": "e7", "turns": _turns(("agent", "Hel\x00lo\x07"))}),
            True,
            warning="control_chars_stripped",
        ),  # noqa: E501
        EdgeCase(
            "unknown_fields_ignored",
            j({"conversation_id": "e8", "turns": _OK, "extra": {"a": 1}}),
            True,
        ),  # noqa: E501
        EdgeCase(
            "unicode_and_emoji",
            j(
                {"conversation_id": "e9", "turns": _turns(("agent", "नमस्ते 🙏 hello"))},
                ensure_ascii=False,
            ),
            True,
        ),  # noqa: E501
        EdgeCase(
            "numeric_text",
            j({"conversation_id": "e10", "turns": [{"role": "agent", "text": 12345}]}),
            True,
        ),  # noqa: E501
        EdgeCase(
            "long_but_within_limit",
            j(
                {
                    "conversation_id": "e11",
                    "turns": _turns(("agent", "y" * (settings.max_turn_chars - 1))),
                }
            ),
            True,
        ),  # noqa: E501
        # ---- rejected ----
        EdgeCase("empty_string", "", False, "empty_record"),
        EdgeCase("whitespace_only", "   \n\t ", False, "empty_record"),
        EdgeCase(
            "truncated_json",
            '{"conversation_id": "x", "turns": [{"role": "agent"',
            False,
            "invalid_json",
        ),  # noqa: E501
        EdgeCase("binary_garbage", "\x01\x02\xff\xfe garbage", False, "invalid_json"),
        EdgeCase("deeply_nested", "[" * 200_000, False, "invalid_json"),
        EdgeCase("json_array", j([1, 2, 3]), False, "not_object"),
        EdgeCase("json_number", "42", False, "not_object"),
        EdgeCase("json_null", "null", False, "not_object"),
        EdgeCase("missing_turns", j({"conversation_id": "r1"}), False, "missing_turns"),
        EdgeCase("empty_turns", j({"conversation_id": "r2", "turns": []}), False, "empty_turns"),
        EdgeCase("turns_wrong_type", j({"conversation_id": "r3", "turns": 5}), False, "bad_turns"),
        EdgeCase(
            "turn_not_object", j({"conversation_id": "r4", "turns": ["hi"]}), False, "bad_turn"
        ),  # noqa: E501
        EdgeCase(
            "unknown_role",
            j({"conversation_id": "r5", "turns": _turns(("robot", "beep"))}),
            False,
            "bad_role",
        ),  # noqa: E501
        EdgeCase(
            "missing_role",
            j({"conversation_id": "r6", "turns": [{"text": "hi"}]}),
            False,
            "bad_role",
        ),  # noqa: E501
        EdgeCase(
            "text_is_list",
            j({"conversation_id": "r7", "turns": [{"role": "agent", "text": ["a"]}]}),
            False,
            "bad_text",
        ),  # noqa: E501
        EdgeCase(
            "all_turns_empty",
            j({"conversation_id": "r8", "turns": [{"role": "agent", "text": ""}]}),
            False,
            "empty_turns",
        ),  # noqa: E501
        EdgeCase(
            "id_too_long", j({"conversation_id": "z" * 129, "turns": _OK}), False, "invalid_id"
        ),  # noqa: E501
        EdgeCase(
            "id_is_object", j({"conversation_id": {"a": 1}, "turns": _OK}), False, "invalid_id"
        ),  # noqa: E501
        EdgeCase(
            "too_many_turns", j({"conversation_id": "r9", "turns": many}), False, "too_many_turns"
        ),  # noqa: E501
        EdgeCase(
            "turn_too_long",
            j({"conversation_id": "r10", "turns": _turns(("agent", big_turn))}),
            False,
            "turn_too_long",
        ),  # noqa: E501
        EdgeCase(
            "payload_too_large", "A" * (settings.max_payload_chars + 1), False, "payload_too_large"
        ),  # noqa: E501
    ]
