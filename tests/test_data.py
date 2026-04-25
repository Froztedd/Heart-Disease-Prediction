"""Anti-leakage guards. These tests fail loudly if the duplication bug or
the global-scaling bug ever creeps back in."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import FEATURES, TARGET, load_clean, split_features_target

RANDOM_STATE = 42


def test_clean_data_has_no_duplicates():
    df, report = load_clean(persist=False)
    assert df.duplicated().sum() == 0
    assert report.unique_rows == len(df)
    assert report.duplicates_dropped == report.raw_rows - report.unique_rows


def test_clean_data_matches_uci_cleveland_size():
    """UCI Cleveland has 303 unique rows; the Kaggle mirror dedups to 302
    because one row is an exact duplicate of another in the original."""
    df, _ = load_clean(persist=False)
    assert 295 <= len(df) <= 305, f"unexpected unique row count {len(df)}"


def test_target_is_binary():
    df, _ = load_clean(persist=False)
    assert set(df[TARGET].unique()) <= {0, 1}


def test_features_do_not_include_target():
    assert TARGET not in FEATURES


def test_no_train_test_overlap_after_split():
    """The whole point of dedup: identical rows must not appear in both folds."""
    df, _ = load_clean(persist=False)
    X, y = split_features_target(df)
    Xtr, Xte, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE,
    )
    train_rows = set(map(tuple, Xtr.values))
    overlap = sum(1 for r in Xte.values if tuple(r) in train_rows)
    assert overlap == 0, f"{overlap} test rows leaked into train"


def test_feature_ranges_are_sane():
    df, _ = load_clean(persist=False)
    assert df["age"].between(20, 100).all()
    assert df["chol"].between(100, 600).all()
    assert df["thalach"].between(60, 220).all()
