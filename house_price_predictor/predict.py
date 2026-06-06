"""Inference wrapper around a trained pipeline with feature-engineering applied."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data import FEATURE_NAMES, add_engineered_features


@dataclass
class HousePricePredictor:
    """Bundle a trained pipeline together with its feature-engineering flag.

    Use :meth:`fit`-style usage via the training module, or load a saved
    model with :meth:`load`. Calling :meth:`predict` accepts either a
    pandas DataFrame or a list of dicts with the eight raw feature
    columns.
    """

    pipeline: object
    engineered_features: bool = True
    model_name: str = ""

    def predict(self, X) -> list[float]:
        df = self._coerce(X)
        if self.engineered_features:
            df = add_engineered_features(df)
        preds = self.pipeline.predict(df)
        return [float(p) for p in preds]

    def predict_one(self, **features: float) -> float:
        return self.predict([features])[0]

    @staticmethod
    def _coerce(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[FEATURE_NAMES].copy()
        df = pd.DataFrame(list(X))
        missing = set(FEATURE_NAMES) - set(df.columns)
        if missing:
            raise ValueError(f"missing required feature columns: {sorted(missing)}")
        return df[FEATURE_NAMES].copy()

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "engineered_features": self.engineered_features,
                    "model_name": self.model_name,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HousePricePredictor":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        return cls(
            pipeline=payload["pipeline"],
            engineered_features=payload.get("engineered_features", True),
            model_name=payload.get("model_name", ""),
        )
