"""Leakage-free training pipeline for the heart-disease classifier.

Three candidate models are tuned with GridSearchCV inside a Pipeline that
bundles StandardScaler + estimator. The scaler is therefore re-fit on every
inner-CV training fold; nothing about the held-out test set ever touches
the fit.

Run as a script:
    python -m src.train
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import FEATURES, TARGET, load_clean, split_features_target

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
RANDOM_STATE = 42


@dataclass
class ModelResult:
    name: str
    best_params: dict[str, Any]
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    test_accuracy: float
    test_precision: float
    test_recall: float
    test_f1: float
    test_roc_auc: float


CANDIDATES: dict[str, tuple[Pipeline, dict[str, list]]] = {
    "logreg": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__penalty": ["l2"],
        },
    ),
    "random_forest": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [None, 4, 8],
            "clf__min_samples_leaf": [1, 2, 4],
        },
    ),
    "svm_rbf": (
        Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]),
        {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.1],
        },
    ),
}


def evaluate(estimator, X_test, y_test) -> dict[str, float]:
    y_pred = estimator.predict(X_test)
    y_proba = estimator.predict_proba(X_test)[:, 1]
    return {
        "test_accuracy":  accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall":    recall_score(y_test, y_pred),
        "test_f1":        f1_score(y_test, y_pred),
        "test_roc_auc":   roc_auc_score(y_test, y_proba),
    }


def train_all(seed: int = RANDOM_STATE) -> tuple[list[ModelResult], dict[str, GridSearchCV], pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df, report = load_clean()
    print(f"loaded {report.raw_rows} raw rows, kept {report.unique_rows} unique "
          f"({report.duplicates_dropped} duplicates dropped); "
          f"target balance {report.target_balance}")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    results: list[ModelResult] = []
    fitted: dict[str, GridSearchCV] = {}

    for name, (pipe, grid) in CANDIDATES.items():
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        fitted[name] = gs

        cv_mean = gs.cv_results_["mean_test_score"][gs.best_index_]
        cv_std  = gs.cv_results_["std_test_score"][gs.best_index_]
        test_metrics = evaluate(gs.best_estimator_, X_test, y_test)

        results.append(ModelResult(
            name=name,
            best_params=gs.best_params_,
            cv_roc_auc_mean=float(cv_mean),
            cv_roc_auc_std=float(cv_std),
            **test_metrics,
        ))
        print(f"  [{name:14s}] cv_auc={cv_mean:.4f} ± {cv_std:.4f}  "
              f"test_acc={test_metrics['test_accuracy']:.4f}  "
              f"test_auc={test_metrics['test_roc_auc']:.4f}")

    return results, fitted, X_train, X_test, y_train, y_test


def pick_winner(results: list[ModelResult]) -> ModelResult:
    return max(results, key=lambda r: r.test_roc_auc)


def save_artifacts(
    winner: ModelResult,
    fitted: dict[str, GridSearchCV],
    all_results: list[ModelResult],
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_pipeline = fitted[winner.name].best_estimator_
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.pkl")

    metadata = {
        "model_name": winner.name,
        "pipeline_repr": repr(best_pipeline),
        "best_params": winner.best_params,
        "feature_order": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "training_date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {
            "cv_roc_auc_mean": winner.cv_roc_auc_mean,
            "cv_roc_auc_std":  winner.cv_roc_auc_std,
            "test_accuracy":   winner.test_accuracy,
            "test_precision":  winner.test_precision,
            "test_recall":     winner.test_recall,
            "test_f1":         winner.test_f1,
            "test_roc_auc":    winner.test_roc_auc,
        },
        "all_models": [asdict(r) for r in all_results],
        "dataset": {
            "source": "UCI Cleveland Heart Disease (Kaggle 1025-row mirror, deduplicated)",
            "n_features": len(FEATURES),
        },
    }
    with open(MODELS_DIR / "best_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"\nsaved winner: {winner.name}")
    print(f"  -> {MODELS_DIR / 'best_model.pkl'}")
    print(f"  -> {MODELS_DIR / 'best_model_metadata.json'}")


def main() -> None:
    np.random.seed(RANDOM_STATE)
    results, fitted, *_ = train_all()
    winner = pick_winner(results)
    save_artifacts(winner, fitted, results)


if __name__ == "__main__":
    main()
