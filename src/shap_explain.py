"""SHAP explanations for individual predictions.

Uses TreeExplainer for tree-based winners and KernelExplainer otherwise. The
background dataset for KernelExplainer is sampled once from the training
slice of the cleaned data and cached on the explainer instance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.data import FEATURES, load_clean, split_features_target
from src.predict import to_frame

RANDOM_STATE = 42


@dataclass
class FeatureImpact:
    feature: str
    value: float
    impact: float  # signed SHAP value, positive = pushes toward disease


def _background(n: int = 100) -> pd.DataFrame:
    df, _ = load_clean(persist=False)
    X, y = split_features_target(df)
    X_train, _, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE,
    )
    return X_train.sample(n=min(n, len(X_train)), random_state=RANDOM_STATE)


def build_explainer(pipeline) -> Any:
    """Build a SHAP explainer matched to the pipeline's final estimator."""
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]
    bg = _background()
    bg_scaled = pd.DataFrame(scaler.transform(bg), columns=FEATURES)

    if isinstance(clf, RandomForestClassifier):
        return shap.TreeExplainer(clf, data=bg_scaled, feature_perturbation="interventional")
    return shap.KernelExplainer(
        lambda x: clf.predict_proba(x)[:, 1],
        bg_scaled.values,
    )


def explain_one(pipeline, features: dict, explainer=None) -> list[FeatureImpact]:
    """Return per-feature SHAP impacts for a single prediction.

    Each impact is signed: positive pushes toward the disease class.
    """
    if explainer is None:
        explainer = build_explainer(pipeline)

    X = to_frame(features)
    X_scaled = pipeline.named_steps["scaler"].transform(X)

    if isinstance(explainer, shap.TreeExplainer):
        sv = explainer.shap_values(X_scaled, check_additivity=False)
        if isinstance(sv, list):  # binary classifier returns list of two arrays
            sv = sv[1]
        values = np.asarray(sv).reshape(-1)
    else:
        values = np.asarray(explainer.shap_values(X_scaled, nsamples=100, silent=True)).reshape(-1)

    return [
        FeatureImpact(feature=f, value=float(features[f]), impact=float(v))
        for f, v in zip(FEATURES, values)
    ]
