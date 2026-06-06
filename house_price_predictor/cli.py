"""Command-line interface for training, comparing, and predicting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import FEATURE_NAMES, load_california
from .predict import HousePricePredictor
from .training import compare_models, train_best


def _cmd_compare(args: argparse.Namespace) -> int:
    data = load_california(test_size=args.test_size, random_state=args.seed)
    reports = compare_models(
        data,
        cv_splits=args.cv_splits,
        random_state=args.seed,
        engineered_features=not args.no_engineered,
        verbose=True,
    )
    print("\n=== Ranked by cross-validated R^2 ===")
    print(f"{'model':22s} {'cv_r2':>8s} {'std':>8s} {'test_r2':>9s} {'mae':>7s} {'rmse':>7s} {'time':>6s}")
    for r in reports:
        print(
            f"{r.name:22s} {r.cv_r2_mean:>8.4f} {r.cv_r2_std:>8.4f} {r.test_r2:>9.4f} "
            f"{r.test_mae:>7.4f} {r.test_rmse:>7.4f} {r.fit_seconds:>5.1f}s"
        )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    data = load_california(test_size=args.test_size, random_state=args.seed)
    pipeline, best, _ = train_best(
        data,
        engineered_features=not args.no_engineered,
        random_state=args.seed,
        verbose=True,
    )
    predictor = HousePricePredictor(
        pipeline=pipeline,
        engineered_features=not args.no_engineered,
        model_name=best.name,
    )
    out = Path(args.out)
    predictor.save(out)
    print(f"\nbest model: {best.name}  (cv R^2={best.cv_r2_mean:.4f}, test R^2={best.test_r2:.4f})")
    print(f"saved predictor to {out}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    predictor = HousePricePredictor.load(args.model)
    if args.json_input:
        rows = json.loads(args.json_input)
        if isinstance(rows, dict):
            rows = [rows]
    elif args.json_file:
        rows = json.loads(Path(args.json_file).read_text())
        if isinstance(rows, dict):
            rows = [rows]
    else:
        print("Provide --json '<...>' or --json-file <path>", file=sys.stderr)
        print(f"Expected feature columns: {FEATURE_NAMES}", file=sys.stderr)
        return 2
    preds = predictor.predict(rows)
    for row, p in zip(rows, preds):
        # target is in units of 100k USD
        usd = p * 100_000
        if args.format == "json":
            print(json.dumps({"input": row, "predicted_value": p, "usd": round(usd, 2)}))
        else:
            print(f"predicted MedHouseVal={p:.3f}  (~${usd:,.0f})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="house-price-predictor",
        description="Train, compare, and run tabular regression models on California Housing.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cmp = sub.add_parser("compare", help="cross-validate every model and rank them")
    p_cmp.add_argument("--cv-splits", type=int, default=5)
    p_cmp.add_argument("--test-size", type=float, default=0.2)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--no-engineered", action="store_true", help="disable engineered features")
    p_cmp.set_defaults(func=_cmd_compare)

    p_tr = sub.add_parser("train", help="train the best model and save it")
    p_tr.add_argument("--out", default="model.pkl")
    p_tr.add_argument("--test-size", type=float, default=0.2)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--no-engineered", action="store_true")
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="predict house price for one or more inputs")
    p_pr.add_argument("--model", default="model.pkl")
    p_pr.add_argument("--json", dest="json_input", help="inline JSON object or array of feature dicts")
    p_pr.add_argument("--json-file", help="path to a JSON file with feature dicts")
    p_pr.add_argument("--format", choices=("text", "json"), default="text")
    p_pr.set_defaults(func=_cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
