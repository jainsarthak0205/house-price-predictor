"""Run the model comparison and pretty-print the leaderboard."""

from __future__ import annotations

from house_price_predictor import compare_models, load_california


def main() -> None:
    data = load_california()
    reports = compare_models(data, verbose=True)
    print("\n=== Leaderboard (sorted by CV R^2) ===")
    for r in reports:
        print(
            f"{r.name:22s}  CV R^2={r.cv_r2_mean:.4f}  test R^2={r.test_r2:.4f}  "
            f"MAE={r.test_mae:.4f}  RMSE={r.test_rmse:.4f}  ({r.fit_seconds:.1f}s)"
        )


if __name__ == "__main__":
    main()
