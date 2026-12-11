"""TF-IDF + Logistic Regression clause-type classifier.

Deliberately simple and transparent: on a ~300-clause synthetic corpus a linear model
over word n-grams plus character n-grams (robust to "Indemnity"/"indemnify"/"indemnification")
trains in well under a second, is fully deterministic, and its calibrated-ish
probabilities give the pipeline a principled trigger for LLM escalation.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .dataset import LabeledClause, generate


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    # scikit-learn 1.10 renamed the inverse-regularisation C to alpha = 1 / C (same model, same results).
    strength = {"alpha": 1 / 8.0} if "alpha" in LogisticRegression().get_params() else {"C": 8.0}
    clf = LogisticRegression(**strength, max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", clf)])


@dataclass
class ClauseClassifier:
    pipeline: Pipeline

    @classmethod
    def train(cls, rows: list[LabeledClause]) -> ClauseClassifier:
        pipe = build_pipeline()
        pipe.fit([r.text for r in rows], [r.label for r in rows])
        return cls(pipe)

    @property
    def labels(self) -> list[str]:
        return list(self.pipeline.classes_)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.pipeline.predict(texts))

    def top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        probs = self.predict_proba([text])[0]
        order = np.argsort(probs)[::-1][:k]
        return [(self.labels[i], float(probs[i])) for i in order]


def template_holdout_split(
    rows: list[LabeledClause], seed: int = 13
) -> tuple[list[LabeledClause], list[LabeledClause]]:
    """Hold out one whole template per class, so test phrasings are unseen during training."""
    rng = random.Random(seed)
    by_label: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_label[r.label].add(r.template_id)
    held_out = {rng.choice(sorted(tids)) for tids in by_label.values()}
    train = [r for r in rows if r.template_id not in held_out]
    test = [r for r in rows if r.template_id in held_out]
    return train, test


@lru_cache(maxsize=1)
def default_classifier() -> ClauseClassifier:
    """Production model: trained on the full synthetic corpus (cached per process)."""
    return ClauseClassifier.train(generate())
