"""Deterministic synthetic dataset: (raw input record, ground-truth label) pairs.

Labels are kept apart from the records the system sees. Every conversation uses its own
RNG derived from (seed, index), so output is reproducible and independent of n.
"""

import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from voiceguard.dataset.builder import Builder
from voiceguard.dataset.families import FAMILIES

_LANGS = ["en", "en-IN", "hi-en"]


@dataclass(frozen=True)
class Label:
    conversation_id: str
    family: str
    template: str  # unique template id, the unit for held-out evaluation splits
    decision: str  # COMPLIANT | VIOLATION | NEEDS_REVIEW
    categories: tuple[str, ...]
    violation_turns: tuple[int, ...]
    turn_categories: tuple[tuple[int, str], ...]  # (turn index, category) pairs
    n_turns: int


def _serialise(conv_id: str, turns: list[tuple[str, str]], rng: random.Random) -> str:
    """Emit the same conversation in one of several realistic input shapes."""
    shape = rng.random()
    if shape < 0.70:
        obj: dict[str, object] = {
            "conversation_id": conv_id,
            "turns": [{"role": r, "text": t} for r, t in turns],
            "metadata": {"channel": "voice", "language": rng.choice(_LANGS)},
        }
    elif shape < 0.82:
        obj = {
            "call_id": conv_id,
            "messages": [
                {"speaker": "assistant" if r == "agent" else "user", "content": t} for r, t in turns
            ],
        }
    elif shape < 0.90:
        obj = {
            "id": conv_id,
            "utterances": [{"from": r.capitalize(), "utterance": t} for r, t in turns],
        }
    else:
        obj = {
            "conversation_id": conv_id,
            "transcript": "\n".join(f"{r.capitalize()}: {t}" for r, t in turns),
        }
    return json.dumps(obj, ensure_ascii=False)


def _heldout_templates() -> frozenset[str]:
    """Deterministic template-level split: in each family, every third template (by sorted
    name) is held out. ML trains only on the rest, so its evaluation is on unseen templates.
    NOTE: the hand-written rules were authored seeing ALL templates, so rule metrics on the
    held-out split are NOT out-of-sample (see docs/ASSUMPTIONS.md)."""
    held: set[str] = set()
    for family in FAMILIES:
        names = sorted(f"{family.name}/{t.__name__}" for t in family.templates)
        held.update(name for i, name in enumerate(names) if i % 3 == 1)
    return frozenset(held)


HELDOUT_TEMPLATES = _heldout_templates()
Split = Literal["all", "train", "heldout"]


def generate_dataset(n: int, seed: int = 7, *, split: Split = "all") -> Iterator[tuple[str, Label]]:
    """Yield n (record, label) pairs from the requested template split.

    Conversation i always has the same content for a given seed (per-index RNG), so
    different splits of the same seed never overlap and prefixes are stable."""
    weights = [f.weight for f in FAMILIES]
    yielded = 0
    i = -1
    while yielded < n:
        i += 1
        if i > 100 * max(n, 1):
            raise RuntimeError("could not find enough conversations for the requested split")
        rng = random.Random(f"{seed}:{i}")
        family = rng.choices(FAMILIES, weights=weights, k=1)[0]
        template = rng.choice(family.templates)
        name = f"{family.name}/{template.__name__}"
        if (split == "train" and name in HELDOUT_TEMPLATES) or (
            split == "heldout" and name not in HELDOUT_TEMPLATES
        ):
            continue
        yielded += 1
        builder = Builder(rng)
        template(builder)
        conv_id = f"conv-{seed}-{i:06d}"
        label = Label(
            conversation_id=conv_id,
            family=family.name,
            template=name,
            decision=family.decision,
            categories=tuple(builder.categories),
            violation_turns=tuple(sorted(set(builder.violation_turns))),
            turn_categories=tuple(sorted(set(builder.turn_categories))),
            n_turns=len(builder.turns),
        )
        yield _serialise(conv_id, builder.turns, rng), label


def write_dataset(
    out_dir: Path, n: int, seed: int = 7, *, split: Split = "all"
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "conversations.jsonl"
    labels_path = out_dir / "labels.jsonl"
    with (
        records_path.open("w", encoding="utf-8") as rec,
        labels_path.open("w", encoding="utf-8") as lab,
    ):
        for raw, label in generate_dataset(n, seed, split=split):
            rec.write(raw + "\n")
            lab.write(json.dumps(asdict(label), ensure_ascii=False) + "\n")
    return records_path, labels_path
