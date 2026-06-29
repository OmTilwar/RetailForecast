"""
Evaluation metrics, hypothesis testing, and feature importance analysis.

Covers:
- RMSPE (Rossmann competition metric), RMSE, MAE, MAPE
- Hypothesis testing: t-test and Mann-Whitney U for promo/competition effects
- Feature importance extraction and ranking
- Time-series cross-validation (expanding window)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Regression Metrics
# ---------------------------------------------------------------------------


def rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Percentage Error — the Rossmann competition metric.

    Measures relative prediction error, penalising large percentage deviations
    more heavily than absolute deviations.
    """
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_model(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Compute all regression metrics.

    Returns:
        Dictionary with RMSPE, RMSE, MAE, and MAPE.
    """
    return {
        "RMSPE": rmspe(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Hypothesis Testing
# ---------------------------------------------------------------------------


def check_promo_effect(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Test whether promotions significantly increase sales.

    Uses Welch's t-test (unequal variances) for the difference in means
    between promo and non-promo days.

    Returns:
        Dictionary with t-statistic, p-value, mean sales for each group,
        and the conclusion.
    """
    promo_sales = df.loc[df["Promo"] == 1, "Sales"].dropna()
    no_promo_sales = df.loc[df["Promo"] == 0, "Sales"].dropna()

    t_stat, p_value = stats.ttest_ind(promo_sales, no_promo_sales, equal_var=False)

    return {
        "test": "Welch's t-test",
        "hypothesis": "Promotions significantly increase daily sales",
        "promo_mean": float(promo_sales.mean()),
        "no_promo_mean": float(no_promo_sales.mean()),
        "promo_lift_pct": float(
            (promo_sales.mean() - no_promo_sales.mean())
            / no_promo_sales.mean()
            * 100
        ),
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
        "conclusion": (
            "Reject H0: Promotions have a statistically significant effect on sales"
            if p_value < 0.05
            else "Fail to reject H0: No significant promo effect detected"
        ),
    }


def check_competition_effect(
    df: pd.DataFrame, distance_threshold: float = 2000.0
) -> Dict[str, Any]:
    """
    Test whether nearby competition affects store sales.

    Uses Mann-Whitney U test (non-parametric, no normality assumption)
    to compare sales distributions of stores with close vs. far competitors.

    Args:
        df: DataFrame with Sales and CompetitionDistance columns.
        distance_threshold: Distance cutoff in metres.

    Returns:
        Dictionary with U-statistic, p-value, medians, and conclusion.
    """
    close = df.loc[df["CompetitionDistance"] < distance_threshold, "Sales"].dropna()
    far = df.loc[df["CompetitionDistance"] >= distance_threshold, "Sales"].dropna()

    if len(close) == 0 or len(far) == 0:
        return {
            "test": "Mann-Whitney U",
            "error": "Insufficient data for one or both groups",
        }

    u_stat, p_value = stats.mannwhitneyu(close, far, alternative="two-sided")

    return {
        "test": "Mann-Whitney U",
        "hypothesis": "Competition proximity significantly affects daily sales",
        "close_median": float(close.median()),
        "far_median": float(far.median()),
        "n_close": len(close),
        "n_far": len(far),
        "U_statistic": float(u_stat),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
        "conclusion": (
            "Reject H0: Competition proximity has a significant effect on sales"
            if p_value < 0.05
            else "Fail to reject H0: No significant competition effect detected"
        ),
    }


def run_hypothesis_tests(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Run all hypothesis tests and return a summary dictionary."""
    return {
        "promo_effect": check_promo_effect(df),
        "competition_effect": check_competition_effect(df),
    }


# ---------------------------------------------------------------------------
# Feature Importance
# ---------------------------------------------------------------------------


def feature_importance(
    model: Any, feature_names: List[str], top_n: int = 15
) -> pd.DataFrame:
    """
    Extract and rank feature importance from a trained LightGBM model.

    Args:
        model: Trained LightGBM Booster or sklearn-API model.
        feature_names: List of feature column names.
        top_n: Number of top features to return.

    Returns:
        DataFrame with columns [feature, importance, importance_pct]
        sorted by importance descending.
    """
    # Handle both Booster and sklearn API
    if hasattr(model, "feature_importance"):
        importances = model.feature_importance(importance_type="gain")
    elif hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        raise ValueError("Model does not expose feature importances")

    fi_df = pd.DataFrame({
        "feature": feature_names[:len(importances)],
        "importance": importances,
    })
    fi_df["importance_pct"] = fi_df["importance"] / fi_df["importance"].sum() * 100
    fi_df = fi_df.sort_values("importance", ascending=False).head(top_n)
    fi_df = fi_df.reset_index(drop=True)

    return fi_df
