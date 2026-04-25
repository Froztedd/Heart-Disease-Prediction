"""Data loading and cleaning for the UCI Cleveland heart-disease dataset.

The raw file shipped in this repo is the Kaggle 1025-row mirror, which has
two issues that `load_clean` corrects:

1. 723 duplicate rows. Without dedup, identical rows leak across train and
   test splits and you get fake 100% accuracy. We drop duplicates on load.

2. Target labels are clinically inverted relative to the column name. In the
   raw file, `target=1` patients are younger, have lower cholesterol, fewer
   diseased vessels, less exercise-induced angina, and lower ST depression
   than `target=0` patients. Every signal flips when you cross-check against
   medical knowledge, so `target=1` in the raw file means *no disease*. We
   flip on load so that downstream `target=1` means "heart disease present"
   and `predict_proba(...)[:, 1]` is the probability of disease.

Use `load_clean` everywhere; never read the raw CSV directly into a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = REPO_ROOT / "data" / "raw" / "heart.csv"
CLEAN_PATH = REPO_ROOT / "data" / "processed" / "heart_clean.csv"

FEATURES: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "target"

VALID_RANGES: dict[str, tuple[float, float]] = {
    "age":      (20, 100),
    "sex":      (0, 1),
    "cp":       (0, 3),
    "trestbps": (80, 220),
    "chol":     (100, 600),
    "fbs":      (0, 1),
    "restecg":  (0, 2),
    "thalach":  (60, 220),
    "exang":    (0, 1),
    "oldpeak":  (0, 7),
    "slope":    (0, 2),
    "ca":       (0, 4),
    "thal":     (0, 3),
}


@dataclass
class DatasetReport:
    raw_rows: int
    unique_rows: int
    duplicates_dropped: int
    target_balance: dict[int, int]


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_clean(
    path: Path | str = RAW_PATH,
    persist: bool = True,
) -> tuple[pd.DataFrame, DatasetReport]:
    """Read the raw CSV, drop duplicate rows, validate schema, return X+y.

    Returns the cleaned frame and a small report you can log or assert on.
    """
    df = load_raw(path)
    raw_rows = len(df)

    expected = set(FEATURES + [TARGET])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"raw frame is missing columns: {sorted(missing)}")

    df = df.drop_duplicates().reset_index(drop=True)

    # see module docstring: flip the inverted labels on load
    df[TARGET] = 1 - df[TARGET]

    for col, (lo, hi) in VALID_RANGES.items():
        out_of_range = ((df[col] < lo) | (df[col] > hi)).sum()
        if out_of_range:
            raise ValueError(
                f"column {col!r} has {out_of_range} values outside [{lo}, {hi}]"
            )

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("target must be binary 0/1")

    report = DatasetReport(
        raw_rows=raw_rows,
        unique_rows=len(df),
        duplicates_dropped=raw_rows - len(df),
        target_balance=df[TARGET].value_counts().to_dict(),
    )

    if persist:
        CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_PATH, index=False)

    return df, report


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[FEATURES].copy(), df[TARGET].copy()
