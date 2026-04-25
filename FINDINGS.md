# Phase 0 Findings: Why the Original Metrics Are Not Real

This document audits the existing repo before any rewrite. Bottom line: the
README's headline numbers (100% train, 100% test, 98.54% CV) are an artifact
of a duplicated dataset and several methodology bugs, not real predictive
performance. Honest performance on the underlying UCI Cleveland data is in
the 77 to 82% accuracy / 0.90 ROC-AUC band, which matches every credible
benchmark for this dataset.

---

## 1. Repo inventory

| File                              | Size   | Purpose                                  |
|-----------------------------------|--------|------------------------------------------|
| `Heart_SVM_Clearfinal.ipynb`      | 291 KB | The notebook the README cites. SVM + AdaBoost. |
| `Heart_Random_Forest.ipynb`       | 105 KB | RandomForest + AdaBoost on a feature subset. |
| `Heart_StandartScaler_SVM.ipynb`  | 110 KB | SVM with `StandardScaler`, AdaBoost wrapper. |
| `heart.csv`                       | 36 KB  | UCI Cleveland, **duplicated** copy (1025 rows). |
| `heart_disease.csv`               | 205 KB | Framingham CHD dataset (4238 rows). Unused. |
| `Readme.md`                       | 2.8 KB | Claims 100/100/98.54%.                   |

MD5: `heart.csv = 4ee20893ad7e2ff8ff5ed8dd0e7f37bc`,
`heart_disease.csv = 7ee8d40e07d9ca15baf1eee74521f3ca`.

## 2. The two CSVs are unrelated datasets

| Property        | `heart.csv`                              | `heart_disease.csv`                      |
|-----------------|------------------------------------------|------------------------------------------|
| Rows            | 1025                                     | 4238                                     |
| Unique rows     | **302**                                  | 4238                                     |
| Duplicates      | **723 (70.5% of file)**                  | 0                                        |
| Columns         | 14 (UCI Cleveland schema)                | 15 (Framingham schema)                   |
| Target          | `target` in {0,1}                        | `Heart_ stroke` in {"No","yes"}          |
| Common columns  | `age` only                               | none                                     |

`heart.csv` is the well-known [Kaggle 1025-row mirror](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
of UCI Cleveland. The original UCI file has **303 rows**. Someone, at some
point, concatenated three near-copies. Every analysis in the repo uses this
duplicated file. `heart_disease.csv` is never loaded by any notebook.

## 3. The dominant bug: duplicate rows leak across the train/test split

When `train_test_split` shuffles 1025 rows that contain only 302 unique
patients, identical rows land in **both** train and test. Empirically (with
`random_state=42`, `stratify=y`):

```
test rows with an identical copy in train: 202/205 = 98.5%
```

The model is essentially asked to predict labels for examples it has already
memorized. With `SVC(C=100, gamma=1, kernel='rbf')`, high-capacity, no
regularization, this directly reproduces the README:

```
SVM(C=100, gamma=1) test acc on the duplicated data: 1.0000
5-fold CV (with duplicates):                          0.9854 ± 0.0131
```

This **is** the 100% / 98.54% from the README, reproduced bit-for-bit.

## 3a. Bonus bug found during the rebuild: target labels are inverted

When the honest pipeline was first trained, demo predictions came out
backwards (a 35-year-old with normal vitals scored as high risk). The
diagnosis: in this Kaggle mirror the `target` column is **clinically
inverted** relative to the column name. Class means tell the story without
ambiguity:

| Feature                      | `target=0` (raw) | `target=1` (raw) | Direction matches "disease" |
|------------------------------|------------------|------------------|------------------------------|
| age (mean)                   | 56.6             | 52.6             | reversed                     |
| sex (1=male)                 | 0.83             | 0.56             | reversed                     |
| chol                         | 251              | 243              | reversed                     |
| thalach (max HR)             | 139              | 158              | reversed (disease = lower HR) |
| exang (exercise angina)      | 0.55             | 0.14             | reversed                     |
| oldpeak (ST depression)      | 1.59             | 0.59             | reversed                     |
| ca (diseased vessels, 0..3)  | 1.17             | 0.34             | reversed                     |

Every single signal contradicts the README's "1 = disease, 0 = no disease".
`target=1` in the raw file is the *healthy* group. The original notebooks
were "right" only by accident: they evaluated against the same flipped
labels they trained on, so accuracy looked fine, but every reported
"probability of disease" was actually a probability of *not having
disease*. Combined with the duplicate-row leak, this means the original
repo's predictions would be **anti-correlated with reality** if anyone
deployed them.

`src/data.py:load_clean` flips the target on load and documents this in
the module docstring so downstream code can assume `target=1` means
"heart disease present".

## 4. Per-notebook methodology bugs (independent of the duplication)

### `Heart_SVM_Clearfinal.ipynb` (the one cited by the README)

1. **Cell 16** reports "training accuracy" by scoring on the **whole
   dataset** (`svclassifier.score(df, y)`), not the train fold. So the 100%
   train accuracy figure is really "(train + test) accuracy" and is
   meaningless.
2. **No feature scaling.** `StandardScaler` is imported but never used; SVC
   with RBF kernel is fit on raw, unscaled features. With `C=100, gamma=1`
   this guarantees memorization.
3. **No `random_state`, no `stratify=y`** in `train_test_split`. The run is
   not reproducible and the class balance of the test fold drifts.
4. **`cross_val_score(model, df, y, cv=5)`** runs CV on the *full* duplicated
   array. Duplicates leak across folds the same way they leak across the
   80/20 split.
5. **AdaBoost wrapping an SVC**: `AdaBoostClassifier(estimator=SVC(...))`
   does not work as people assume; AdaBoost requires `predict_proba` or a
   meaningful `decision_function` weighting, and stacking it on top of an
   already-overfit base estimator just propagates the leakage.

### `Heart_StandartScaler_SVM.ipynb`

1. **Drops 5 of 13 features** (`cp`, `restecg`, `slope`, `ca`, `thal`). These
   are the most predictive features in this dataset. Despite the handicap,
   the duplicate-row leak still drives test accuracy to ~100%.
2. **Mismatched preprocessing in CV**: the model is trained on
   `StandardScaler(X_train)` output but `cross_val_score(model, df, target,
   cv=5)` is then called on **unscaled** raw data, so the CV number does
   not even reflect the training pipeline.
3. **Hardcoded Windows path**: `r"C:\Users\pr503\Projects\Heart\heart.csv"`.
   Won't run anywhere else without manual edits.
4. Same missing `random_state` / `stratify` / `Pipeline` issues as above.

### `Heart_Random_Forest.ipynb`

1. Same hardcoded Windows path.
2. Same 5-feature drop as the StandardScaler-SVM notebook.
3. Same global `cross_val_score` over duplicated data.
4. AdaBoost-on-RandomForest is conceptually fine but redundant. RF is
   already a bagged ensemble; boosting it adds noise without a clear gain.
5. `test_size=0.25`, no `random_state`, no `stratify`.

## 5. Honest, leakage-free baseline

Same data, but: deduplicate, flip the inverted target, then use a
`Pipeline(StandardScaler -> clf)` so scaling is fit on each train fold only;
`StratifiedKFold(shuffle=True, random_state=42)`; tune with `GridSearchCV`
on ROC-AUC.

```
unique rows: 302, target balance {0: 164, 1: 138}

model           cv_roc_auc           test_acc   test_roc_auc
LogReg          0.907 ± 0.031        0.787      0.887
RandomForest    0.917 ± 0.026        0.820      0.892
SVM-RBF         0.907 ± 0.026        0.803      0.892
```

Random Forest wins by a hair (test ROC-AUC 0.892, test accuracy 0.820); SVM
ties on AUC. These numbers sit squarely inside the published UCI Cleveland
benchmark range (80 to 86% accuracy, 0.88 to 0.92 AUC). The original 100%
/ 98.54% figures should never have been reported.

## 6. Before / after summary

| Metric            | Original repo (leaky) | Honest rebuild (target) |
|-------------------|-----------------------|-------------------------|
| Train accuracy    | 100% (scored on full data) | not the right metric to highlight |
| Test accuracy     | 100%                  | ~80 to 85%              |
| 5-fold CV         | 98.54%                | ~0.90 ROC-AUC           |
| Reproducibility   | no `random_state`, hardcoded Windows paths | seed-pinned, Pipeline-based |
| Preprocessing     | scaler fit globally / never used; duplicates retained | dedup, then split, then Pipeline-internal scaling |
| Cross-validation  | run on duplicated full data | `StratifiedKFold` on dedup'd data, scoring=ROC-AUC |
| Feature set       | 8 of 13 in two notebooks | all 13                  |

## 7. Plan for Phase 1

1. Drop `heart_disease.csv`. It is a different dataset (Framingham CHD)
   and mixing it in is out of scope. Removed from the repo.
2. Use `heart.csv`, **but deduplicate immediately** on load. Save the
   cleaned 302-row table to `data/processed/heart_clean.csv`.
3. Build `01_honest_analysis.ipynb` around a `sklearn.pipeline.Pipeline` so
   leakage is structurally impossible.
4. Compare LogisticRegression, RandomForest, SVC(RBF) with `GridSearchCV(cv=5,
   scoring='roc_auc')`. Only the inner CV touches the train fold.
5. Final reporting: accuracy, precision, recall, F1, ROC-AUC, calibration,
   all on the held-out 20% test set, evaluated **once**.
6. Save the winning estimator to `models/best_model.pkl` plus a JSON
   metadata sidecar (model class, hyperparameters, feature order, training
   date, exact metrics).
7. Add `tests/test_data.py` that asserts: zero duplicate rows after cleaning;
   no train/test row overlap after split; target column never appears among
   features.

---

**Status**: Phase 0 complete. Phase 1 in progress on branch `polish-v2`.
