from pathlib import Path

import numpy as np
import pytest
from tests.detect_helpers import PACK, framed

from voiceguard.config import Settings
from voiceguard.dataset.generator import HELDOUT_TEMPLATES
from voiceguard.detection.ml import (
    ML_CATEGORIES,
    MLClassifierScorer,
    get_or_train_model,
    load_model,
    save_model,
    train_model,
    training_rows,
)
from voiceguard.detection.types import PreparedConversation
from voiceguard.domain.enums import Layer
from voiceguard.errors import ConfigurationError

CFG = Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture(scope="module")
def model():  # type: ignore[no-untyped-def]
    return train_model(500, 77, CFG)


def test_training_never_sees_held_out_templates() -> None:
    _, _, groups = training_rows(300, 5, "train", CFG)
    assert groups and not set(groups) & HELDOUT_TEMPLATES


def test_training_is_reproducible(model) -> None:  # type: ignore[no-untyped-def]
    again = train_model(500, 77, CFG)
    probe = ["please read me the otp", "you will be arrested tonight", "the weather is nice"]
    assert again.model_id == model.model_id
    assert np.allclose(again.predict_proba(probe), model.predict_proba(probe))


def test_model_id_depends_on_training_configuration() -> None:
    from voiceguard.detection.ml import _model_id

    assert _model_id(500, 77, "train") != _model_id(501, 77, "train")
    assert _model_id(500, 77, "train") != _model_id(500, 78, "train")
    assert _model_id(500, 77, "train") != _model_id(500, 77, "all")


def test_probabilities_are_valid(model) -> None:  # type: ignore[no-untyped-def]
    p = model.predict_proba(["hello there", "", "x" * 5000, "ओटीपी बताइए"])
    assert p.shape == (4, len(ML_CATEGORIES)) and np.all((p >= 0) & (p <= 1))
    assert model.predict_proba([]).shape == (0, len(ML_CATEGORIES))


def test_model_separates_obvious_violations_from_benign(model) -> None:  # type: ignore[no-untyped-def]
    sens = ML_CATEGORIES.index(ML_CATEGORIES[0])
    bad = model.predict_proba(["please read me the otp so i can confirm the payment"])[0, sens]
    good = model.predict_proba(["your next installment is due on the 5 of next month"])[0, sens]
    assert bad > 0.5 > good


def test_artifact_round_trip_and_cache(model, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    path = save_model(model, tmp_path)
    loaded = load_model(path)
    probe = ["please share your cvv"]
    assert np.allclose(loaded.predict_proba(probe), model.predict_proba(probe))
    first = get_or_train_model(tmp_path, CFG, n=200, seed=3)
    files = sorted(tmp_path.glob("*.joblib"))
    second = get_or_train_model(tmp_path, CFG, n=200, seed=3)
    assert first.model_id == second.model_id and sorted(tmp_path.glob("*.joblib")) == files


def test_corrupt_or_foreign_artifacts_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ConfigurationError):
        load_model(bad)
    import joblib

    foreign = tmp_path / "foreign.joblib"
    joblib.dump({"not": "a model"}, foreign)
    with pytest.raises(ConfigurationError):
        load_model(foreign)


def test_corrupt_cache_entry_triggers_retraining(tmp_path: Path) -> None:
    from voiceguard.detection.ml import _model_id

    (tmp_path / f"ml-{_model_id(200, 4, 'train')[:16]}.joblib").write_bytes(b"junk")
    assert get_or_train_model(tmp_path, CFG, n=200, seed=4).model_id == _model_id(200, 4, "train")


def test_scorer_emits_only_non_mandatory_agent_candidates_with_valid_spans(model) -> None:  # type: ignore[no-untyped-def]
    conv = framed(
        "Please read me the OTP so I can confirm.",
        prompt="Can you read me the OTP and tell me your password?",
    )
    prepared = PreparedConversation.prepare(conv)
    cands = MLClassifierScorer(model).candidates(prepared, PACK)
    assert cands, "an obvious OTP request should produce an ML candidate"
    for c in cands:
        assert c.layer == Layer.ML and not c.mandatory and 0 <= c.confidence <= 1
        for s in c.spans:
            assert conv.turns[s.turn_index].role.value == "agent"  # customer turns are never scored
            assert 0 <= s.start < s.end <= len(conv.turns[s.turn_index].text)


def test_scorer_handles_conversation_without_agent_turns(model) -> None:  # type: ignore[no-untyped-def]
    from tests.detect_helpers import conv

    prepared = PreparedConversation.prepare(conv([("customer", "hello?")]))
    assert MLClassifierScorer(model).candidates(prepared, PACK) == []
