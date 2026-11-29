"""Fixed baseline pipelines and development-only cross-validation."""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import FEATURES
from src.preprocessing import build_preprocessor

MODEL_ORDER = (
    "Logistic Regression", "KNN", "Decision Tree", "Random Forest",
)
METRICS = ("f1", "recall", "precision", "balanced_accuracy", "roc_auc")


def build_models():
    """Return fresh unfitted pipelines, ordered for deterministic exact ties."""
    classifiers = [
        LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000,
                           class_weight=None, random_state=42),
        KNeighborsClassifier(n_neighbors=5, weights="uniform",
                             metric="minkowski", p=2, n_jobs=1),
        DecisionTreeClassifier(criterion="gini", splitter="best",
                               random_state=42, class_weight=None),
        RandomForestClassifier(n_estimators=100, criterion="gini",
                               max_features="sqrt", bootstrap=True,
                               random_state=42, class_weight=None, n_jobs=1),
    ]
    return {
        name: Pipeline([
            ("preprocess", build_preprocessor(
                categorical_imputation="constant"
            )),
            ("classifier", classifier),
        ])
        for name, classifier in zip(MODEL_ORDER, classifiers)
    }


def build_folds(x, y):
    """Reproduce the five development folds used in Issue #5."""
    return list(StratifiedKFold(
        n_splits=5, shuffle=True, random_state=42
    ).split(x, y))


def score_predictions(y, predictions, probabilities):
    """Compute CKD-positive metrics and [Not CKD, CKD] confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return dict(
        f1=f1_score(y, predictions, zero_division=0),
        recall=recall_score(y, predictions, zero_division=0),
        precision=precision_score(y, predictions, zero_division=0),
        balanced_accuracy=balanced_accuracy_score(y, predictions),
        roc_auc=roc_auc_score(y, probabilities),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def evaluate_models(x, y, models, folds):
    """Return fold aggregates and in-memory OOF arrays; never persist records.

    Call with development data from load_exploration_data only. The caller
    verifies the original partition boundary. No fitted object is returned.
    """
    if (x.shape != (320, 24) or x.columns.tolist() != FEATURES
            or not x.index.equals(y.index) or not x.index.is_unique
            or y.isna().any() or set(y) != {0, 1}):
        raise ValueError("Expected aligned development features and binary y.")
    folds = list(folds)
    coverage = np.zeros(len(x), dtype=int)
    if len(folds) != 5:
        raise ValueError("Expected five shared development folds.")
    for train, valid in folds:
        train, valid = np.asarray(train), np.asarray(valid)
        if (not np.issubdtype(train.dtype, np.integer)
                or not np.issubdtype(valid.dtype, np.integer)
                or train.ndim != 1 or valid.ndim != 1
                or len(train) != 256 or len(valid) != 64
                or not np.array_equal(
                    np.sort(np.concatenate([train, valid])), np.arange(len(x))
                ) or y.iloc[train].nunique() != 2
                or y.iloc[valid].nunique() != 2):
            raise ValueError("Invalid training/validation partition.")
        coverage[valid] += 1
    if not np.all(coverage == 1):
        raise ValueError("Validation folds must cover every row exactly once.")
    records, oof = [], {}
    for name, pipeline in models.items():
        probabilities = np.full(len(x), np.nan)
        for fold, (train, valid) in enumerate(folds, 1):
            fitted = clone(pipeline)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                start = time.perf_counter()
                fitted.fit(x.iloc[train], y.iloc[train])
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                classes = np.asarray(fitted.classes_)
                positive = np.flatnonzero(classes == 1)
                if len(positive) != 1:
                    raise ValueError("Classifier has no unique CKD class.")
                probability = fitted.predict_proba(x.iloc[valid])[
                    :, positive[0]
                ]
                predict_seconds = time.perf_counter() - start
            if (not np.isfinite(probability).all()
                    or np.any((probability < 0) | (probability > 1))):
                raise ValueError("Invalid CKD probabilities.")
            probabilities[valid] = probability
            predictions = (probability >= 0.5).astype(int)
            records.append(dict(
                model=name, fold=fold,
                **score_predictions(y.iloc[valid], predictions, probability),
                fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                warnings=" | ".join(
                    f"{w.category.__name__}: {w.message}" for w in caught
                ),
            ))
        oof[name] = {
            "probabilities": probabilities,
            "predictions": (probabilities >= 0.5).astype(int),
        }
    return pd.DataFrame(records), oof


def select_candidate(results):
    """Rank mean F1, recall, then the predefined exact-tie model order."""
    means = results.groupby("model")[["f1", "recall"]].mean()
    return min(means.index, key=lambda name: (
        -means.loc[name, "f1"], -means.loc[name, "recall"],
        MODEL_ORDER.index(name),
    ))
