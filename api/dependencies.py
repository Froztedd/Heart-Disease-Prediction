"""Startup-time dependencies: model, SHAP explainer, healthy-cohort stats.

Everything in here is loaded once at app start and reused across all
requests. No request handler should touch disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.data import FEATURES, VALID_RANGES, load_clean, split_features_target

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = REPO_ROOT / "models" / "best_model.pkl"
METADATA_PATH = REPO_ROOT / "models" / "best_model_metadata.json"
RANDOM_STATE = 42

# Per-feature display metadata used by /metadata.
FEATURE_DISPLAY: dict[str, dict] = {
    "age":      {"description": "Age in years",                          "type": "continuous"},
    "sex":      {"description": "Biological sex",                        "type": "binary",
                 "categories": {0: "Female", 1: "Male"}},
    "cp":       {"description": "Chest pain type",                       "type": "categorical",
                 "categories": {0: "Type 0", 1: "Type 1", 2: "Type 2", 3: "Type 3"}},
    "trestbps": {"description": "Resting blood pressure (mmHg)",         "type": "continuous"},
    "chol":     {"description": "Serum cholesterol (mg/dl)",             "type": "continuous"},
    "fbs":      {"description": "Fasting blood sugar > 120 mg/dl",       "type": "binary",
                 "categories": {0: "No", 1: "Yes"}},
    "restecg":  {"description": "Resting ECG result",                    "type": "categorical",
                 "categories": {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}},
    "thalach":  {"description": "Maximum heart rate achieved",           "type": "continuous"},
    "exang":    {"description": "Exercise-induced angina",               "type": "binary",
                 "categories": {0: "No", 1: "Yes"}},
    "oldpeak":  {"description": "ST depression induced by exercise",     "type": "continuous"},
    "slope":    {"description": "Slope of peak exercise ST segment",     "type": "categorical",
                 "categories": {0: "Upsloping", 1: "Flat", 2: "Downsloping"}},
    "ca":       {"description": "Major vessels colored by fluoroscopy",  "type": "categorical",
                 "categories": {0: "0", 1: "1", 2: "2", 3: "3", 4: "4"}},
    "thal":     {"description": "Thalassemia result",                    "type": "categorical",
                 "categories": {0: "0", 1: "Normal", 2: "Fixed defect", 3: "Reversible defect"}},
}


@dataclass
class AppContext:
    model: object                     # sklearn Pipeline
    metadata: dict
    explainer: shap.Explainer | None  # None means "fall back to a runtime explainer"
    explainer_kind: str               # "tree", "linear", "kernel"
    healthy_cohort: pd.DataFrame      # scaled feature frame, target=0 only
    feature_order: list[str]


def _build_explainer(pipeline, X_train_scaled: pd.DataFrame):
    """Match the explainer to the final estimator."""
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, RandomForestClassifier):
        # TreeExplainer doesn't need a background dataset, but providing one
        # gives us interventional (causal) attributions instead of path-dependent.
        return shap.TreeExplainer(clf, data=X_train_scaled,
                                   feature_perturbation="interventional"), "tree"
    if isinstance(clf, LogisticRegression):
        return shap.LinearExplainer(clf, X_train_scaled), "linear"
    bg = X_train_scaled.sample(80, random_state=RANDOM_STATE).values
    return shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg), "kernel"


def build_context() -> AppContext:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"no model at {MODEL_PATH}. Run `python -m src.train` first."
        )

    pipeline = joblib.load(MODEL_PATH)
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    df, _ = load_clean(persist=False)
    X, y = split_features_target(df)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE,
    )
    scaler = pipeline.named_steps["scaler"]
    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURES)

    explainer, kind = _build_explainer(pipeline, X_train_scaled)

    # Only the healthy slice gets used for population_comparison percentiles.
    healthy_cohort = X_train.loc[y_train == 0].reset_index(drop=True)

    return AppContext(
        model=pipeline,
        metadata=metadata,
        explainer=explainer,
        explainer_kind=kind,
        healthy_cohort=healthy_cohort,
        feature_order=FEATURES,
    )


def shap_values_for(ctx: AppContext, X_scaled: pd.DataFrame) -> np.ndarray:
    """Return a (n_features,) SHAP vector for the disease (positive) class."""
    e = ctx.explainer
    if ctx.explainer_kind == "tree":
        sv = e.shap_values(X_scaled, check_additivity=False)
        sv = np.asarray(sv)
        # Newer shap returns (n, n_features, n_classes); older returns list-of-2.
        if sv.ndim == 3:
            sv = sv[..., 1]
        elif isinstance(sv, list):
            sv = sv[1]
        return np.asarray(sv).reshape(-1)
    if ctx.explainer_kind == "linear":
        return np.asarray(e.shap_values(X_scaled)).reshape(-1)
    return np.asarray(e.shap_values(X_scaled, nsamples=200, silent=True)).reshape(-1)


def percentile_in_healthy(ctx: AppContext, feature: str, value: float) -> float:
    """Percentile rank of `value` within the healthy training cohort."""
    series = ctx.healthy_cohort[feature].values
    # Average of "<" and "<=" gives a stable rank for repeated values.
    below = float((series < value).mean())
    at_or_below = float((series <= value).mean())
    return 100.0 * (below + at_or_below) / 2.0


__all__ = [
    "AppContext",
    "FEATURE_DISPLAY",
    "VALID_RANGES",
    "build_context",
    "shap_values_for",
    "percentile_in_healthy",
]
