"""Training, evaluation, and model-comparison helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from .data import HousingData, add_engineered_features
from .models import build_models


@dataclass
class ScoreReport:
    name: str
    cv_r2_mean: float
    cv_r2_std: float
    test_r2: float
    test_mae: float
    test_rmse: float
    fit_seconds: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "cv_r2_mean": self.cv_r2_mean,
            "cv_r2_std": self.cv_r2_std,
            "test_r2": self.test_r2,
            "test_mae": self.test_mae,
            "test_rmse": self.test_rmse,
            "fit_seconds": self.fit_seconds,
        }


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[float, float, float]:
    """Return ``(R², MAE, RMSE)`` on a held-out test set."""
    preds = model.predict(X_test)
    return (
        float(r2_score(y_test, preds)),
        float(mean_absolute_error(y_test, preds)),
        float(np.sqrt(mean_squared_error(y_test, preds))),
    )


def compare_models(
    data: HousingData,
    *,
    cv_splits: int = 5,
    random_state: int = 0,
    engineered_features: bool = True,
    verbose: bool = False,
) -> list[ScoreReport]:
    """Train, CV-evaluate, and score every model on ``data``.

    Returns a list of :class:`ScoreReport`, sorted by descending CV R².
    """
    X_train = data.X_train
    X_test = data.X_test
    if engineered_features:
        X_train = add_engineered_features(X_train)
        X_test = add_engineered_features(X_test)

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    reports: list[ScoreReport] = []

    for name, pipeline in build_models(random_state=random_state).items():
        if verbose:
            print(f"=== {name} ===")
        t0 = time.time()
        scores = cross_val_score(pipeline, X_train, data.y_train, cv=cv, scoring="r2", n_jobs=-1)
        pipeline.fit(X_train, data.y_train)
        elapsed = time.time() - t0
        test_r2, test_mae, test_rmse = evaluate(pipeline, X_test, data.y_test)
        report = ScoreReport(
            name=name,
            cv_r2_mean=float(scores.mean()),
            cv_r2_std=float(scores.std()),
            test_r2=test_r2,
            test_mae=test_mae,
            test_rmse=test_rmse,
            fit_seconds=elapsed,
        )
        reports.append(report)
        if verbose:
            print(
                f"  CV R^2: {report.cv_r2_mean:.4f} +/- {report.cv_r2_std:.4f}  "
                f"test R^2: {report.test_r2:.4f}  test MAE: {report.test_mae:.4f}  "
                f"({report.fit_seconds:.1f}s)"
            )

    reports.sort(key=lambda r: r.cv_r2_mean, reverse=True)
    return reports


def train_best(
    data: HousingData,
    *,
    engineered_features: bool = True,
    random_state: int = 0,
    verbose: bool = False,
):
    """Run :func:`compare_models`, refit the best model on the full train set, and return it.

    Returns ``(pipeline, ScoreReport, all_reports)``.
    """
    reports = compare_models(
        data,
        random_state=random_state,
        engineered_features=engineered_features,
        verbose=verbose,
    )
    best = reports[0]
    X_train = data.X_train
    if engineered_features:
        X_train = add_engineered_features(X_train)
    pipeline = build_models(random_state=random_state)[best.name]
    pipeline.fit(X_train, data.y_train)
    return pipeline, best, reports
