"""
Python-based feature engineering for retail demand forecasting.

Complements the SQL features from data_loader.py with:
- Calendar decomposition (day, month, week, boolean flags)
- Categorical encoding for LightGBM
- Competition duration calculation
- Time-based train/validation split (no data leakage)
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Features used by the LightGBM model
FEATURE_COLS: List[str] = [
    # Store identity and metadata
    "Store", "DayOfWeek", "Promo", "SchoolHoliday", "Promo2",
    "StoreType_encoded", "Assortment_encoded", "StateHoliday_encoded",
    "CompetitionDistance", "competition_proximity_encoded",
    # Calendar features
    "day", "month", "year", "week_of_year",
    "is_weekend", "is_month_start", "is_month_end",
    # Time-series features (built by SQL in data_loader)
    "sales_lag_7d", "sales_lag_14d", "sales_lag_28d",
    "sales_roll_7d_avg", "sales_roll_30d_avg", "sales_roll_30d_std",
    "promo_rate_30d",
    # Store-level features (built by SQL in data_loader)
    "store_avg_sales", "store_sales_volatility", "sales_quartile",
    "yoy_growth_pct",
    # Derived
    "competition_open_months",
]

TARGET_COL: str = "Sales"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar features and encode categoricals on top of SQL-enriched data.

    Args:
        df: DataFrame with SQL features from build_sql_features().

    Returns:
        DataFrame with all features ready for modeling.
    """
    df = df.copy()

    # ------------------------------------------------------------------
    # Calendar features from Date
    # ------------------------------------------------------------------
    df["day"] = df["Date"].dt.day
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["DayOfWeek"].isin([6, 7])).astype(int)
    df["is_month_start"] = df["Date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["Date"].dt.is_month_end.astype(int)

    # ------------------------------------------------------------------
    # Competition open duration (months since competitor opened)
    # ------------------------------------------------------------------
    df["competition_open_months"] = (
        (df["year"] - df["CompetitionOpenSinceYear"]) * 12
        + (df["month"] - df["CompetitionOpenSinceMonth"].fillna(0))
    )
    df["competition_open_months"] = df["competition_open_months"].clip(lower=0)
    df.loc[df["CompetitionOpenSinceYear"].isna(), "competition_open_months"] = np.nan

    # ------------------------------------------------------------------
    # Categorical encoding (label encoding for LightGBM)
    # ------------------------------------------------------------------
    _encode_map: Dict[str, Dict] = {
        "StoreType": {"a": 0, "b": 1, "c": 2, "d": 3},
        "Assortment": {"a": 0, "b": 1, "c": 2},
        "StateHoliday": {"0": 0, "a": 1, "b": 2, "c": 3},
        "competition_proximity": {
            "very_close": 0, "close": 1, "moderate": 2, "far": 3,
        },
    }

    for col, mapping in _encode_map.items():
        encoded_col = f"{col}_encoded"
        if col in df.columns:
            df[encoded_col] = df[col].map(mapping).fillna(-1).astype(int)

    print(
        f"[feature_eng] Time features added: "
        f"{df.shape[0]:,} rows x {df.shape[1]} cols"
    )
    return df


def prepare_train_val_split(
    df: pd.DataFrame,
    val_days: int = 42,
    feature_cols: List[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """
    Time-based train/validation split (last N days = validation).

    Uses an expanding-window approach to prevent data leakage:
    all validation dates are strictly after all training dates.

    Args:
        df: Feature-engineered DataFrame.
        val_days: Number of trailing days for validation (default 42 = 6 weeks).
        feature_cols: Columns to use as features. Defaults to FEATURE_COLS.

    Returns:
        (X_train, y_train, X_val, y_val, feature_cols)
    """
    feature_cols = feature_cols or FEATURE_COLS

    # Filter to available columns only (some may be missing in synthetic data)
    available = [c for c in feature_cols if c in df.columns]

    max_date = df["Date"].max()
    val_cutoff = max_date - pd.Timedelta(days=val_days)

    train_mask = df["Date"] <= val_cutoff
    val_mask = df["Date"] > val_cutoff

    X_train = df.loc[train_mask, available]
    y_train = df.loc[train_mask, TARGET_COL]
    X_val = df.loc[val_mask, available]
    y_val = df.loc[val_mask, TARGET_COL]

    print(
        f"[feature_eng] Split: train={X_train.shape[0]:,} rows "
        f"(up to {val_cutoff.date()}), "
        f"val={X_val.shape[0]:,} rows "
        f"(after {val_cutoff.date()})"
    )
    return X_train, y_train, X_val, y_val, available
