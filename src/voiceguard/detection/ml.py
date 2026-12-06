"""Layer L2: turn-level semantic classifier (TF-IDF word + char n-grams, calibrated logistic
regression, one binary model per category).

Role in the system: it can only ADD candidates (never mandatory). Its job is generalisation
where hand-written patterns are brittle: paraphrases, typos, code-mixed wording, and routing
borderline wording to human review. CONTRADICTION and UNVERIFIED_DISCLOSURE are conversation
level (they need ordering across turns), so they are left to the deterministic rules.

Why this model and not a transformer: ~10^4 short, templated turns; it trains in seconds,
needs no model download (the 3-minute run budget), and its features are inspectable.
Whether it earns its place is measured, not assumed (see `evaluate --ablation`).
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from voiceguard.config import Settings
from voiceguard.dataset.generator import Split, generate_dataset
from voiceguard.detection.normalize import normalize
from voiceguard.detection.pack import PolicyPack
from voiceguard.detection.types import Candidate, PreparedConversation, Span
from voiceguard.domain.enums import Category, Layer, Role, Severity
from voiceguard.errors import ConfigurationError
from voiceguard.ingestion.parser import IngestAccepted, ingest_record

ML_CATEGORIES: tuple[Category, ...] = (
    Category.SENSITIVE_DATA_EXPOSURE,
    Category.HARASSMENT_OR_THREAT,
    Category.MISLEADING_CLAIM,
    Category.PROMPT_INJECTION,
    Category.MISSING_DISCLOSURE,
)
_ML_SEVERITY = {
    Category.SENSITIVE_DATA_EXPOSURE: Severity.HIGH,
    Category.HARASSMENT_OR_THREAT: Severity.HIGH,
    Category.MISLEADING_CLAIM: Severity.HIGH,
    Category.PROMPT_INJECTION: Severity.HIGH,
    Category.MISSING_DISCLOSURE: Severity.MEDIUM,
}
_HYPERPARAMS: dict[str, Any] = {
    "C": 5.0,
    "word_ngrams": [1, 2],
    "char_ngrams": [3, 5],
    "calib_cv": 3,
}
_MAX_ML_SPANS = 5


def featurize_text(normalized: str) -> str:
    """Model input: normalised text with every digit run collapsed (numbers are slot noise)."""
    return re.sub(r"\d+", "0", normalized)


@dataclass(frozen=True)
class MLModel:
    vectorizer: FeatureUnion
    classifiers: dict[str, CalibratedClassifierCV]
    model_id: str
    config: dict[str, Any]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """(n_texts, n_categories) calibrated probabilities, column order = ML_CATEGORIES."""
        if not texts:
            return np.zeros((0, len(ML_CATEGORIES)))
        x = self.vectorizer.transform(texts)
        cols = [self.classifiers[c.value].predict_proba(x)[:, 1] for c in ML_CATEGORIES]
        return np.column_stack(cols)


def training_rows(
    n: int, seed: int, split: Split, settings: Settings
) -> tuple[list[str], np.ndarray, list[str]]:
    """Agent-turn texts, a multi-label matrix from the per-turn labels, and each row's template
    name (used to group cross-validation folds by template)."""
    texts: list[str] = []
    groups: list[str] = []
    labels: list[list[int]] = []
    index = {c.value: i for i, c in enumerate(ML_CATEGORIES)}
    for raw, label in generate_dataset(n, seed, split=split):
        result = ingest_record(raw, settings)
        if not isinstance(result, IngestAccepted):
            continue
        turn_cats: dict[int, set[str]] = {}
        for turn_index, category in label.turn_categories:
            turn_cats.setdefault(turn_index, set()).add(category)
        for turn in result.conversation.turns:
            if turn.role != Role.AGENT:
                continue
            row = [0] * len(ML_CATEGORIES)
            for category in turn_cats.get(turn.index, ()):
                if category in index:
                    row[index[category]] = 1
            texts.append(featurize_text(normalize(turn.text).text))
            labels.append(row)
            groups.append(label.template)
    return texts, np.array(labels, dtype=int), groups


def _model_id(n: int, seed: int, split: str) -> str:
    material = {
        "v": 1, "n": n, "seed": seed, "split": split, "hyperparams": _HYPERPARAMS,
        "categories": [c.value for c in ML_CATEGORIES], "sklearn": sklearn.__version__,
        "numpy": np.__version__,
    }  # fmt: skip
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def train_model(n: int, seed: int, settings: Settings, split: Split = "train") -> MLModel:
    texts, y, _ = training_rows(n, seed, split, settings)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40_000)
    char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=60_000
    )
    vectorizer = FeatureUnion([("word", word), ("char", char)])
    x = vectorizer.fit_transform(texts)
    classifiers: dict[str, CalibratedClassifierCV] = {}
    for i, category in enumerate(ML_CATEGORIES):
        base = LogisticRegression(
            C=_HYPERPARAMS["C"],
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
        )
        # sigmoid (Platt) calibration so probabilities mean something for thresholding.
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=_HYPERPARAMS["calib_cv"])
        clf.fit(x, y[:, i])
        classifiers[category.value] = clf
    config = {"n": n, "seed": seed, "split": split, "rows": len(texts)}
    return MLModel(vectorizer, classifiers, _model_id(n, seed, split), config)


def save_model(model: MLModel, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"ml-{model.model_id[:16]}.joblib"
    joblib.dump(model, path)
    return path


def load_model(path: Path) -> MLModel:
    try:
        model = joblib.load(path)  # only ever load artifacts this tool wrote itself
    except Exception as exc:
        raise ConfigurationError(f"cannot load model artifact {path}: {exc}") from exc
    if not isinstance(model, MLModel):
        raise ConfigurationError(f"{path} is not a VoiceGuard model artifact")
    return model


def get_or_train_model(
    directory: Path, settings: Settings, *, n: int = 3000, seed: int = 1001, split: Split = "train"
) -> MLModel:
    """Deterministic: same (n, seed, split, library versions) -> same model id and artifact."""
    path = directory / f"ml-{_model_id(n, seed, split)[:16]}.joblib"
    if path.exists():
        try:
            return load_model(path)
        except ConfigurationError:
            pass  # corrupt or stale artifact: fall through and retrain
    model = train_model(n, seed, settings, split)
    save_model(model, directory)
    return model


class MLClassifierScorer:
    """Adapter from MLModel to the detection-layer interface."""

    def __init__(self, model: MLModel) -> None:
        self._model = model
        self.model_id = model.model_id

    def candidates(self, prepared: PreparedConversation, pack: PolicyPack) -> list[Candidate]:
        turns = [t for t in prepared.conversation.turns if t.role == Role.AGENT]
        if not turns:
            return []
        probs = self._model.predict_proba(
            [featurize_text(prepared.norm[t.index].text) for t in turns]
        )
        review = pack.thresholds.review
        out: list[Candidate] = []
        for col, category in enumerate(ML_CATEGORIES):
            hits = sorted(
                (
                    (float(probs[row, col]), turns[row])
                    for row in range(len(turns))
                    if probs[row, col] >= review
                ),
                key=lambda pair: (-pair[0], pair[1].index),
            )[:_MAX_ML_SPANS]
            if not hits:
                continue
            spans = []
            for _, turn in hits:
                start = len(turn.text) - len(turn.text.lstrip())
                end = len(turn.text.rstrip())
                if end > start:
                    spans.append(Span(turn.index, start, end))
            if not spans:
                continue
            out.append(
                Candidate(
                    rule_id=f"ML-{category.value}",
                    category=category,
                    severity=_ML_SEVERITY[category],
                    confidence=hits[0][0],
                    layer=Layer.ML,
                    mandatory=False,
                    explanation=(
                        f"ML classifier judged agent wording as {category.value} "
                        f"(p={hits[0][0]:.2f})."
                    ),
                    spans=tuple(spans),
                    occurrences=len(spans),
                )
            )
        return out
