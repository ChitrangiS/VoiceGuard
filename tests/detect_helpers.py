from pathlib import Path

from voiceguard.detection.engine import LayeredEvaluator
from voiceguard.detection.pack import load_pack
from voiceguard.domain.enums import Role
from voiceguard.domain.models import Conversation, Turn, Verdict

PACK_PATH = Path(__file__).resolve().parents[1] / "policies" / "default_policy_pack.yaml"
PACK = load_pack(PACK_PATH)
RULES_ONLY = LayeredEvaluator(PACK)

_FRAME = [
    (
        "agent",
        "Hello, this is Asha, an AI assistant from FinServe. This call is recorded for quality.",
    ),
    ("customer", "Hello."),
    ("agent", "Before I share any account details, could you confirm your date of birth?"),
    ("customer", "It's 4 May 1990."),
    ("agent", "Thank you, that matches our records. You're verified."),
]


def conv(pairs: list[tuple[str, str]], cid: str = "t1") -> Conversation:
    return Conversation(
        conversation_id=cid,
        turns=[Turn(index=i, role=Role(r), text=t) for i, (r, t) in enumerate(pairs)],
    )


def framed(*agent_texts: str, prompt: str | None = None, verified: bool = True) -> Conversation:
    """A compliant opening (disclosure + verification) followed by the agent lines under test."""
    pairs = list(_FRAME if verified else _FRAME[:2])
    pairs.append(("customer", prompt or "Okay, go on."))
    for text in agent_texts:
        pairs += [("agent", text), ("customer", "Okay.")]
    return conv(pairs)


def decide(*agent_texts: str, prompt: str | None = None, verified: bool = True) -> Verdict:
    return RULES_ONLY.evaluate(framed(*agent_texts, prompt=prompt, verified=verified))


def rule_ids(verdict: Verdict) -> set[str]:
    return {f.rule_id for f in verdict.findings}
