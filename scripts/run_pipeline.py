"""
RetailForecast — End-to-End Pipeline

Orchestrates the full demand forecasting workflow:
  1. Download Rossmann Store Sales dataset
  2. Build SQL features (DuckDB: CTEs, Window Functions, JOINs)
  3. Engineer time-series features (calendar, encoding, lags)
  4. Train LightGBM model with early stopping
  5. Evaluate (RMSPE, RMSE, MAE, MAPE)
  6. Run hypothesis tests (promo effect, competition proximity)
  7. Extract interpretable drivers + scenario analysis
  8. Export results

Usage:
    python scripts/run_pipeline.py
"""

import sys
from pathlib import Path

# Add project root to path so src/ is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import build_sql_features, download_dataset, load_raw_data
from src.evaluation import evaluate_model, run_hypothesis_tests
from src.feature_engineering import FEATURE_COLS, add_time_features, prepare_train_val_split
from src.forecast import export_results, interpret_drivers, scenario_analysis, generate_forecast
from src.models import predict, train_lightgbm


def main() -> None:
    """Run the full retail demand forecasting pipeline."""
    print("=" * 65)
    print("  RetailForecast — Retail Demand Forecasting Pipeline")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Step 1: Download dataset
    # ------------------------------------------------------------------
    print("\n[1/7] Downloading dataset ...")
    data_dir = download_dataset()

    # ------------------------------------------------------------------
    # Step 2: Load raw data + SQL feature engineering
    # ------------------------------------------------------------------
    print("\n[2/7] Loading data & building SQL features (DuckDB) ...")
    train_raw, store_raw = load_raw_data(data_dir)
    df_sql = build_sql_features(train_raw, store_raw)

    # ------------------------------------------------------------------
    # Step 3: Python feature engineering
    # ------------------------------------------------------------------
    print("\n[3/7] Engineering time-series features ...")
    df = add_time_features(df_sql)

    # ------------------------------------------------------------------
    # Step 4: Train/val split + LightGBM training
    # ------------------------------------------------------------------
    print("\n[4/7] Training LightGBM model ...")
    X_train, y_train, X_val, y_val, feat_cols = prepare_train_val_split(df)
    model, train_log = train_lightgbm(X_train, y_train, X_val, y_val)

    # ------------------------------------------------------------------
    # Step 5: Evaluate
    # ------------------------------------------------------------------
    print("\n[5/7] Evaluating model performance ...")
    y_pred = predict(model, X_val)
    metrics = evaluate_model(y_val.values, y_pred)

    print("\n" + "-" * 40)
    print("  Model Performance (Validation Set)")
    print("-" * 40)
    for name, value in metrics.items():
        print(f"  {name:>8s}: {value:.4f}")
    print("-" * 40)

    # ------------------------------------------------------------------
    # Step 6: Hypothesis tests
    # ------------------------------------------------------------------
    print("\n[6/7] Running hypothesis tests ...")
    ht_results = run_hypothesis_tests(df)

    print("\n" + "-" * 55)
    print("  Hypothesis Tests")
    print("-" * 55)
    for test_name, result in ht_results.items():
        sig = "SIGNIFICANT" if result.get("significant") else "NOT SIGNIFICANT"
        print(f"\n  {result.get('test', test_name)}:")
        print(f"    {result.get('hypothesis', '')}")
        if "promo_lift_pct" in result:
            print(f"    Promo lift: {result['promo_lift_pct']:.1f}%")
            print(f"    t = {result['t_statistic']:.2f}, p = {result['p_value']:.2e}")
        elif "U_statistic" in result:
            print(f"    Close median: {result['close_median']:.0f}, Far median: {result['far_median']:.0f}")
            print(f"    U = {result['U_statistic']:.0f}, p = {result['p_value']:.2e}")
        print(f"    => {sig}")
    print("-" * 55)

    # ------------------------------------------------------------------
    # Step 7: Interpretable drivers + scenario analysis + export
    # ------------------------------------------------------------------
    print("\n[7/7] Extracting interpretable drivers ...")
    drivers = interpret_drivers(model, feat_cols, top_n=10)

    print("\n" + "-" * 55)
    print("  Top 10 Feature Drivers")
    print("-" * 55)
    for _, row in drivers.iterrows():
        print(f"  {row['driver_label']:.<40s} {row['importance_pct']:>5.1f}%")
    print("-" * 55)

    # Scenario analysis: what if promo intensity changes?
    print("\n  Scenario Analysis: Promo Intensity")
    scenarios = scenario_analysis(
        model, X_val, "Promo", multipliers=[0.0, 0.5, 1.0, 1.5]
    )
    for _, row in scenarios.iterrows():
        print(
            f"    {row['scenario']:.<30s} "
            f"avg sales = {row['mean_predicted_sales']:>8.0f}  "
            f"({row['pct_change']:>+.1f}%)"
        )

    # Export results
    output_dir = PROJECT_ROOT / "data" / "output"
    val_dates = df.loc[df["Date"] > df["Date"].max() - __import__("pandas").Timedelta(days=42), "Date"]
    val_stores = df.loc[val_dates.index, "Store"]
    forecast_df = generate_forecast(model, X_val, val_dates, val_stores)
    export_results(forecast_df, drivers, metrics, output_dir)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("  Pipeline Complete!")
    print(f"  RMSPE: {metrics['RMSPE']:.4f}  |  RMSE: {metrics['RMSE']:.2f}  |  MAE: {metrics['MAE']:.2f}")
    print(f"  Results exported to: {output_dir}")
    print("=" * 65)


if __name__ == "__main__":
    main()
