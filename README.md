# house-price-predictor

Compare four tabular regression models — linear, ridge, random forest,
and gradient boosting — on the California Housing dataset, pick the
winner by cross-validated R², and ship it as a saveable predictor with
a JSON-driven CLI.

## Install

```bash
pip install -r requirements.txt        # or: pip install -e .
pip install -r requirements-dev.txt    # for tests
```

## Compare models

```bash
python -m house_price_predictor compare
```

```
=== Ranked by cross-validated R^2 ===
model                     cv_r2      std   test_r2     mae    rmse   time
gradient_boosting        0.8139   0.0035    0.8200  0.3316  0.4844  39.1s
random_forest            0.7960   0.0064    0.7999  0.3344  0.5108   9.5s
ridge                    0.6703   0.0105    0.6020  0.4891  0.7204   2.2s
linear                   0.6703   0.0105    0.6019  0.4891  0.7205   4.0s
```

(your numbers will be close; the exact values depend on the train/test split seed)

## Train the best model

```bash
python -m house_price_predictor train --out model.pkl
```

Internally this is `compare` followed by refitting the top-ranked model
on the full training set and pickling a :class:`HousePricePredictor`.

## Predict

Pass one row inline:

```bash
python -m house_price_predictor predict --model model.pkl --json '{
  "MedInc": 5.0, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.0,
  "Population": 1200, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25
}'
# -> predicted MedHouseVal=2.812  (~$281,200)
```

Or a JSON file of records, with JSON-line output for downstream tooling:

```bash
python -m house_price_predictor predict --model model.pkl --json-file rows.json --format json
```

## Python API

```python
from house_price_predictor import load_california, train_best, HousePricePredictor

data = load_california()
pipeline, best, _ = train_best(data, verbose=True)
predictor = HousePricePredictor(pipeline=pipeline, model_name=best.name)
predictor.save("model.pkl")

price = predictor.predict_one(
    MedInc=5.0, HouseAge=20, AveRooms=6.0, AveBedrms=1.0,
    Population=1200, AveOccup=3.0, Latitude=34.05, Longitude=-118.25,
)
print(f"predicted price: ${price * 100_000:,.0f}")
```

## Features

The raw dataset has eight features. The package adds three cheap ratio
features that meaningfully help the linear models:

- `RoomsPerHousehold = AveRooms / AveOccup`
- `BedroomsPerRoom = AveBedrms / AveRooms`
- `PopulationPerHousehold = Population / AveOccup`

Disable them with `--no-engineered` for an apples-to-apples comparison.

## Tests

```bash
pytest
```

Tests use small subsamples to stay fast; the integration test exercises
training → save → reload → predict end-to-end.

## License

MIT — see [LICENSE](LICENSE).
