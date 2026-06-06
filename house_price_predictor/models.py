"""Reusable model factory: linear, ridge, random forest, gradient boosting."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ["linear", "ridge", "random_forest", "gradient_boosting"]


def _scaled(estimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def build_models(random_state: int = 0) -> dict[str, Pipeline]:
    """Return a dict of name -> sklearn-compatible pipeline.

    Linear-family models are wrapped with a StandardScaler; tree-based
    models don't need scaling but still get the same pipeline shape so
    callers can treat them uniformly.
    """
    return {
        "linear": _scaled(LinearRegression()),
        "ridge": _scaled(Ridge(alpha=1.0, random_state=random_state)),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                )
            ]
        ),
        "gradient_boosting": Pipeline(
            [
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        random_state=random_state,
                    ),
                )
            ]
        ),
    }
