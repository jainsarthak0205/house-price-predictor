"""Integration tests: training, model comparison, save/load, CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from house_price_predictor import (
    FEATURE_NAMES,
    HousePricePredictor,
    build_models,
    compare_models,
    load_california,
)
from house_price_predictor.cli import main as cli_main
from house_price_predictor.data import add_engineered_features
from house_price_predictor.training import train_best


@pytest.fixture(scope="module")
def small_data():
    """A tiny subsample of California Housing to keep tests under a few seconds."""
    data = load_california(test_size=0.2, random_state=0)
    data.X_train = data.X_train.head(800).reset_index(drop=True)
    data.y_train = data.y_train.head(800).reset_index(drop=True)
    data.X_test = data.X_test.head(200).reset_index(drop=True)
    data.y_test = data.y_test.head(200).reset_index(drop=True)
    return data


def test_dataset_shape_and_columns():
    data = load_california()
    assert list(data.X_train.columns) == FEATURE_NAMES
    assert len(data.X_train) + len(data.X_test) == 20_640
    assert data.y_train.name == "MedHouseVal"


def test_add_engineered_features_adds_three_columns():
    data = load_california()
    out = add_engineered_features(data.X_train.head(5))
    new_cols = set(out.columns) - set(data.X_train.columns)
    assert new_cols == {"RoomsPerHousehold", "BedroomsPerRoom", "PopulationPerHousehold"}
    assert not out[list(new_cols)].isna().any().any()


def test_build_models_returns_four_pipelines():
    models = build_models()
    assert set(models) == {"linear", "ridge", "random_forest", "gradient_boosting"}
    for name, pipeline in models.items():
        # every pipeline should have a 'model' step
        assert "model" in dict(pipeline.steps)


def test_compare_models_ranks_at_least_one_good_model(small_data):
    reports = compare_models(small_data, cv_splits=3, random_state=0)
    assert len(reports) == 4
    best = reports[0]
    # majority-baseline R^2 on California Housing is 0; require comfortably above
    assert best.cv_r2_mean > 0.5
    assert best.test_r2 > 0.5


def test_train_best_returns_a_fitted_pipeline(small_data):
    pipeline, best, reports = train_best(small_data, random_state=0)
    # picking from reports must agree with the returned best
    assert best.name == reports[0].name
    preds = pipeline.predict(add_engineered_features(small_data.X_test))
    assert len(preds) == len(small_data.X_test)


def test_predictor_roundtrip(tmp_path, small_data):
    pipeline, best, _ = train_best(small_data, random_state=0)
    predictor = HousePricePredictor(pipeline=pipeline, model_name=best.name)
    path = tmp_path / "p.pkl"
    predictor.save(path)
    reloaded = HousePricePredictor.load(path)

    sample = small_data.X_test.head(3).to_dict("records")
    assert reloaded.predict(sample) == predictor.predict(sample)
    assert reloaded.model_name == best.name


def test_predictor_predict_one_accepts_kwargs(small_data):
    pipeline, _, _ = train_best(small_data, random_state=0)
    predictor = HousePricePredictor(pipeline=pipeline)
    sample = small_data.X_test.iloc[0].to_dict()
    out = predictor.predict_one(**sample)
    assert isinstance(out, float)
    assert 0.0 < out < 10.0  # target is in 100k USD; California prices live in this band


def test_predictor_rejects_missing_columns(small_data):
    pipeline, _, _ = train_best(small_data, random_state=0)
    predictor = HousePricePredictor(pipeline=pipeline)
    sample = small_data.X_test.head(1).to_dict("records")[0]
    sample.pop("MedInc")
    with pytest.raises(ValueError, match="missing required feature columns"):
        predictor.predict([sample])


@pytest.fixture
def patched_load(monkeypatch, small_data):
    """Make `cli` calls fast by swapping the dataset loader for a 1k-row sample."""
    from house_price_predictor import cli as cli_module

    def _fake(test_size: float = 0.2, random_state: int = 0):
        return small_data

    monkeypatch.setattr(cli_module, "load_california", _fake)
    return small_data


def test_cli_compare_runs(capsys, patched_load):
    rc = cli_main(["compare", "--cv-splits", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Ranked by cross-validated R^2" in out


def test_cli_train_then_predict_json(tmp_path: Path, capsys, patched_load):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--out", str(model_path), "--seed", "0"])
    assert rc == 0
    capsys.readouterr()

    sample = patched_load.X_test.head(1).to_dict("records")
    rc = cli_main(
        [
            "predict",
            "--model",
            str(model_path),
            "--json",
            json.dumps(sample),
            "--format",
            "json",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out.strip().splitlines()
    payload = json.loads(out[-1])
    assert "predicted_value" in payload
    assert payload["predicted_value"] > 0
