import copy
import re
from pathlib import Path

import pytest
import yaml
from tests.detect_helpers import PACK, PACK_PATH

from voiceguard.detection.pack import load_pack
from voiceguard.errors import ConfigurationError


def _write(tmp_path: Path, mutate) -> Path:  # type: ignore[no-untyped-def]
    data = copy.deepcopy(yaml.safe_load(PACK_PATH.read_text(encoding="utf-8")))
    mutate(data)
    path = tmp_path / "pack.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_default_pack_loads_and_digest_is_stable() -> None:
    assert len(PACK.rules) >= 9
    assert load_pack(PACK_PATH).digest() == PACK.digest()


def test_changing_a_rule_changes_the_digest(tmp_path: Path) -> None:
    def tweak(d):  # type: ignore[no-untyped-def]
        d["rules"][0]["confidence"] = 0.5

    assert load_pack(_write(tmp_path, tweak)).digest() != PACK.digest()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["rules"].append(dict(d["rules"][0])),  # duplicate id
        lambda d: d["rules"][0]["patterns"].append("{no_such_lexicon}"),
        lambda d: d["rules"][0]["patterns"].append("(unclosed"),
        lambda d: d["thresholds"].update(review=0.9, violation=0.5),
        lambda d: d["rules"][0].update(type="telepathy"),
        lambda d: d["rules"][0].update(severity="CATASTROPHIC"),
        lambda d: d["rules"][0].update(confidence=1.5),
    ],
    ids=[
        "dup-id",
        "unknown-placeholder",
        "bad-regex",
        "threshold-order",
        "unknown-type",
        "bad-severity",
        "bad-confidence",
    ],
)
def test_invalid_packs_never_load(tmp_path: Path, mutate) -> None:  # type: ignore[no-untyped-def]
    from voiceguard.detection.rules import build_rules

    with pytest.raises(ConfigurationError):
        build_rules(load_pack(_write(tmp_path, mutate)))


def _secret() -> re.Pattern[str]:
    return re.compile(r"\b" + PACK.expand("{secret}") + r"(?![a-z0-9])")


@pytest.mark.parametrize(
    "text",
    [
        "otp",
        "o t p",
        "0tp",
        "o-t-p",
        "c v v",
        "cvv",
        "one time password",
        "atm pin",
        "passw0rd",
        "p@ssword",
    ],
)
def test_fuzzy_secret_lexicon_matches_obfuscations(text: str) -> None:
    assert _secret().search(text)


@pytest.mark.parametrize(
    "text", ["hotpot", "spin", "pinned", "opinion", "your pin code is 462001", "pin-code", "potpie"]
)
def test_fuzzy_secret_lexicon_avoids_innocent_words(text: str) -> None:
    assert not _secret().search(text)
