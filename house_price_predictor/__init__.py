"""house_price_predictor — tabular regression on the California Housing dataset."""

from .data import load_california, FEATURE_NAMES, TARGET_NAME
from .models import build_models, MODEL_NAMES
from .training import compare_models, train_best, evaluate
from .predict import HousePricePredictor

__all__ = [
    "load_california",
    "FEATURE_NAMES",
    "TARGET_NAME",
    "build_models",
    "MODEL_NAMES",
    "compare_models",
    "train_best",
    "evaluate",
    "HousePricePredictor",
]
__version__ = "0.1.0"
