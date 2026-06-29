"""
Forecast generation and interpretable driver analysis.

Produces:
- SKU-level demand forecasts
- Feature importance rankings as interpretable drivers
- Scenario analysis (e.g., what-if promo intensity changes)
- Structured JSON/CSV output for downstream consumption
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation import feature_importance


def generate_forecast(
    model: Any,
    X: pd.DataFrame,
    dates: pd.Series,
    stores: pd.Series,
) -> pd.DataFrame:
    """
    Generate demand forecasts and attach metadata.

    Args:
        model: Trained LightGBM model.
        X: Feature DataFrame for prediction period.
        dates: Corresponding Date series.
        stores: Corresponding Store series.

    Returns:
        DataFrame with columns [Store, Date, predicted_sales].
    """
    from src.models import predict

    preds = predict(model, X)

    forecast_df = pd.DataFrame({
        "Store": stores.values,
        "Date": dates.values,
        "predicted_sales": preds,
    })
    forecast_df = forecast_df.sort_values(["Store", "Date"]).reset_index(drop=True)

    print(
        f"[forecast] Generated {forecast_df.shape[0]:,} forecasts "
        f"across {forecast_df['Store'].nunique()} stores"
    )
    return forecast_df


def interpret_drivers(
    model: Any,
    feature_names: List[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Extract interpretable drivers from the trained model.

    Maps raw feature importance to business-readable driver names
    suitable for stakeholder communication and scenario planning.

    Returns:
        DataFrame with columns [feature, importance, importance_pct, driver_label].
    """
    fi = feature_importance(model, feature_names, top_n=top_n)

    # Map technical feature names to business-readable labels
    driver_labels = {
        "sales_roll_30d_avg": "30-Day Sales Trend",
        "sales_roll_7d_avg": "Weekly Sales Momentum",
        "store_avg_sales": "Store Baseline Performance",
        "sales_lag_7d": "Same-Day-Last-Week Sales",
        "sales_lag_14d": "Two-Weeks-Ago Sales",
        "sales_lag_28d": "Four-Weeks-Ago Sales",
        "DayOfWeek": "Day of Week Effect",
        "Promo": "Promotional Activity",
        "month": "Seasonal (Monthly) Pattern",
        "day": "Day-of-Month Effect",
        "CompetitionDistance": "Competition Proximity",
        "store_sales_volatility": "Store Sales Volatility",
        "promo_rate_30d": "Recent Promo Intensity",
        "sales_roll_30d_std": "Sales Volatility (30-Day)",
        "yoy_growth_pct": "Year-over-Year Growth",
        "sales_quartile": "Store Performance Tier",
        "is_weekend": "Weekend Effect",
        "week_of_year": "Week-of-Year Seasonality",
        "competition_open_months": "Competition Duration",
        "SchoolHoliday": "School Holiday Effect",
    }

    fi["driver_label"] = fi["feature"].map(driver_labels).fillna(fi["feature"])
    return fi


def scenario_analysis(
    model: Any,
    X_base: pd.DataFrame,
    feature_name: str,
    multipliers: List[float],
) -> pd.DataFrame:
    """
    What-if scenario analysis: vary a feature and observe predicted impact.

    Example: What happens to forecasted sales if promo intensity
    increases by 50%?

    Args:
        model: Trained model.
        X_base: Baseline feature DataFrame.
        feature_name: Feature to vary.
        multipliers: List of multipliers to apply (e.g., [0.5, 1.0, 1.5, 2.0]).

    Returns:
        DataFrame with columns [scenario, multiplier, mean_predicted_sales, pct_change].
    """
    from src.models import predict

    base_preds = predict(model, X_base)
    base_mean = float(np.mean(base_preds))

    results = []
    for mult in multipliers:
        X_scenario = X_base.copy()
        if feature_name in X_scenario.columns:
            X_scenario[feature_name] = X_scenario[feature_name] * mult
        scenario_preds = predict(model, X_scenario)
        scenario_mean = float(np.mean(scenario_preds))

        results.append({
            "scenario": f"{feature_name} x{mult}",
            "multiplier": mult,
            "mean_predicted_sales": round(scenario_mean, 2),
            "pct_change": round((scenario_mean - base_mean) / base_mean * 100, 2),
        })

    return pd.DataFrame(results)


def export_results(
    forecast_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    metrics: Dict[str, float],
    output_dir: Path,
) -> None:
    """
    Export forecast results as structured JSON and CSV for downstream use.

    Args:
        forecast_df: Forecast DataFrame.
        drivers_df: Interpretable drivers DataFrame.
        metrics: Evaluation metrics dictionary.
        output_dir: Directory to write output files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    forecast_df.to_csv(output_dir / "forecast.csv", index=False)
    drivers_df.to_csv(output_dir / "drivers.csv", index=False)

    summary = {
        "metrics": metrics,
        "top_drivers": drivers_df[["feature", "driver_label", "importance_pct"]].to_dict(
            orient="records"
        ),
        "forecast_stores": int(forecast_df["Store"].nunique()),
        "forecast_rows": int(forecast_df.shape[0]),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[forecast] Results exported to {output_dir}")
