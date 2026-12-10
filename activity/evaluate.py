from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from activity.windows import FEATURES


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def group_cv_scores(model, windows, n_splits: int = 5) -> np.ndarray:
    X = windows[FEATURES]
    y = windows["activity"]
    groups = windows["subject_id"]
    scores: list[float] = []
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = fold_model.predict(X.iloc[test_idx])
        scores.append(f1_score(y.iloc[test_idx], pred, average="macro"))
    return np.asarray(scores, dtype=float)


def out_of_fold(model, windows, n_splits: int = 5) -> np.ndarray:
    X = windows[FEATURES]
    y = windows["activity"]
    groups = windows["subject_id"]
    preds = np.empty(len(windows), dtype=object)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        fold_model = clone(model)
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = fold_model.predict(X.iloc[test_idx])
    return preds


def bootstrap_ci(y_true, y_pred, groups, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)

    point = float(f1_score(y_true, y_pred, average="macro"))

    subjects = np.unique(groups)
    subj_indices = {s: np.where(groups == s)[0] for s in subjects}
    rng = np.random.default_rng(seed)

    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(subjects, size=len(subjects), replace=True)
        idx = np.concatenate([subj_indices[s] for s in sample])
        scores[i] = f1_score(y_true[idx], y_pred[idx], average="macro")

    alpha = (1 - level) / 2
    low, high = np.quantile(scores, [alpha, 1 - alpha])
    return (point, float(low), float(high))
