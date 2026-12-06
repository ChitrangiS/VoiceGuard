"""Reproduce how thresholds.review was chosen (see policies/default_policy_pack.yaml).

Template-grouped cross-validation on the TRAINING templates only (the held-out templates are
never touched), mimicking the shift to unseen wording. Usage:
    PYTHONPATH=src python scripts/select_review_threshold.py
"""

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

from voiceguard.config import Settings
from voiceguard.detection.ml import ML_CATEGORIES, training_rows

settings = Settings()
texts_l, y, groups_l = training_rows(3000, 1001, "train", settings)
texts, groups = np.array(texts_l, dtype=object), np.array(groups_l)
oof = np.zeros(y.shape, dtype=float)
for tr, te in GroupKFold(n_splits=4).split(texts, y, groups):
    vec = FeatureUnion(
        [
            (
                "w",
                TfidfVectorizer(
                    ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000
                ),
            ),
            (
                "c",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=60000,
                ),
            ),
        ]
    )
    xtr, xte = vec.fit_transform(list(texts[tr])), vec.transform(list(texts[te]))
    for i in range(y.shape[1]):
        if y[tr, i].sum() < 6:
            continue
        base = LogisticRegression(
            C=5, class_weight="balanced", max_iter=2000, solver="liblinear", random_state=1001
        )
        oof[te, i] = (
            CalibratedClassifierCV(base, method="sigmoid", cv=3)
            .fit(xtr, y[tr, i])
            .predict_proba(xte)[:, 1]
        )

negative = y.sum(axis=1) == 0
print(
    "threshold  "
    + "  ".join(f"{c.value[:10]:>11}" for c in ML_CATEGORIES)
    + "   FP-rate-on-negative-turns"
)
for t in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
    cells = []
    for i in range(y.shape[1]):
        pred = oof[:, i] >= t
        tp = int((pred & (y[:, i] == 1)).sum())
        fp = int((pred & (y[:, i] == 0)).sum())
        cells.append(f"R{tp / max(int(y[:, i].sum()), 1):.2f}/P{tp / max(tp + fp, 1):.2f}")
    print(
        f"{t:<9}  "
        + "  ".join(f"{c:>11}" for c in cells)
        + f"   {(oof >= t).any(axis=1)[negative].mean():.4f}"
    )
