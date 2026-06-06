"""Load and split the California Housing dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_NAME = "MedHouseVal"


@dataclass
class HousingData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X_train.columns)


def load_california(test_size: float = 0.2, random_state: int = 0) -> HousingData:
    """Fetch the California Housing dataset and return a train/test split.

    Targets are in units of 100 000 USD (e.g. ``2.5`` means $250 000).
    """
    bunch = fetch_california_housing(as_frame=True)
    X = bunch.frame[FEATURE_NAMES].copy()
    y = bunch.frame[bunch.target_names[0]].rename(TARGET_NAME)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return HousingData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add a handful of cheap interaction / ratio features.

    These help linear models considerably and do not hurt tree-based ones.
    """
    X = X.copy()
    X["RoomsPerHousehold"] = X["AveRooms"] / np.maximum(X["AveOccup"], 1e-6)
    X["BedroomsPerRoom"] = X["AveBedrms"] / np.maximum(X["AveRooms"], 1e-6)
    X["PopulationPerHousehold"] = X["Population"] / np.maximum(X["AveOccup"], 1e-6)
    return X
