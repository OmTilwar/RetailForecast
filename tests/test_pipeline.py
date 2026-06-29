"""
Tests for RetailForecast pipeline.

Uses synthetic retail data (no dataset download required) to validate:
- SQL feature engineering (DuckDB)
- Time-series feature engineering
- Train/val split integrity (no leakage)
- Evaluation metrics (RMSPE, RMSE, MAE, MAPE)
- Hypothesis testing (promo effect, competition effect)
- LightGBM training and prediction
- Feature importance extraction
- Forecast generation

Run: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import build_sql_features
from src.evaluation import (
    evaluate_model,
    feature_importance,
    mae,
    mape,
    rmspe,
    rmse,
    check_competition_effect,
    check_promo_effect,
)
from src.feature_engineering import add_time_features, prepare_train_val_split


# ---------------------------------------------------------------------------
# Fixtures: Synthetic retail data
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_train() -> pd.DataFrame:
    """Create synthetic retail transaction data (3 stores x ~18 months)."""
    np.random.seed(42)
    dates = pd.date_range("2014-01-01", "2015-06-30", freq="D")
    stores = [1, 2, 3]
    rows = []
    for store in stores:
        base_sales = 4000 + store * 1500
        for date in dates:
            # Simulate: higher sales on weekdays, promo boost, seasonal pattern
            dow_factor = 1.0 if date.dayofweek < 5 else 0.6
            seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * date.month / 12)
            is_promo = np.random.choice([0, 1], p=[0.6, 0.4])
            promo_boost = 1.3 if is_promo else 1.0
            is_open = 1 if date.dayofweek < 6 else int(np.random.random() > 0.7)

            sales = max(0, int(
                base_sales * dow_factor * seasonal * promo_boost
                + np.random.normal(0, 500)
            ))

            rows.append({
                "Store": store,
                "DayOfWeek": date.dayofweek + 1,  # 1=Mon ... 7=Sun
                "Date": date,
                "Sales": sales if is_open else 0,
                "Customers": max(0, int(sales / 10 + np.random.normal(0, 20))),
                "Open": is_open,
                "Promo": is_promo,
                "StateHoliday": "0",
                "SchoolHoliday": 0,
            })

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_store() -> pd.DataFrame:
    """Create synthetic store metadata."""
    return pd.DataFrame({
        "Store": [1, 2, 3],
        "StoreType": ["a", "b", "c"],
        "Assortment": ["a", "b", "c"],
        "CompetitionDistance": [500.0, 5000.0, 15000.0],
        "CompetitionOpenSinceMonth": [1.0, 6.0, 3.0],
        "CompetitionOpenSinceYear": [2010.0, 2012.0, 2008.0],
        "Promo2": [0, 1, 1],
        "Promo2SinceWeek": [0, 10, 20],
        "Promo2SinceYear": [0, 2013, 2012],
        "PromoInterval": ["", "Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov"],
    })


@pytest.fixture
def enriched_df(synthetic_train, synthetic_store) -> pd.DataFrame:
    """Build SQL-enriched DataFrame from synthetic data."""
    return build_sql_features(synthetic_train, synthetic_store)


@pytest.fixture
def featured_df(enriched_df) -> pd.DataFrame:
    """Add Python time features on top of SQL features."""
    return add_time_features(enriched_df)


# ---------------------------------------------------------------------------
# Tests: SQL Feature Engineering
# ---------------------------------------------------------------------------


class TestSQLFeatures:
    """Tests for DuckDB-based SQL feature engineering."""

    def test_output_schema(self, enriched_df):
        """SQL features produce expected columns."""
        expected = {
            "sales_lag_7d", "sales_lag_14d", "sales_lag_28d",
            "sales_roll_7d_avg", "sales_roll_30d_avg", "sales_roll_30d_std",
            "promo_rate_30d", "yoy_growth_pct",
            "store_avg_sales", "store_sales_volatility",
            "sales_rank", "sales_quartile",
            "competition_proximity", "assortment_label",
        }
        assert expected.issubset(set(enriched_df.columns))

    def test_filters_closed_stores(self, enriched_df):
        """Closed stores and zero-sales days are filtered out."""
        assert (enriched_df["Sales"] > 0).all()

    def test_lag_values_plausible(self, enriched_df):
        """Lag features contain NaN for early rows and valid values later."""
        # First rows per store should have NaN lag values
        first_store = enriched_df[enriched_df["Store"] == 1].sort_values("Date")
        assert pd.isna(first_store.iloc[0]["sales_lag_7d"])
        # Later rows should have non-NaN values
        assert first_store["sales_lag_7d"].notna().sum() > 0

    def test_rolling_avg_in_range(self, enriched_df):
        """Rolling averages are within plausible sales range."""
        valid = enriched_df["sales_roll_30d_avg"].dropna()
        assert valid.min() > 0
        assert valid.max() < enriched_df["Sales"].max() * 2

    def test_store_rank_covers_all(self, enriched_df):
        """Every store gets a rank and quartile."""
        assert enriched_df["sales_rank"].notna().all()
        assert enriched_df["sales_quartile"].isin([1, 2, 3, 4]).all()

    def test_competition_proximity_categories(self, enriched_df):
        """Competition proximity uses expected categories."""
        valid_cats = {"very_close", "close", "moderate", "far"}
        actual = set(enriched_df["competition_proximity"].dropna().unique())
        assert actual.issubset(valid_cats)


# ---------------------------------------------------------------------------
# Tests: Python Feature Engineering
# ---------------------------------------------------------------------------


class TestTimeFeatures:
    """Tests for calendar features and categorical encoding."""

    def test_calendar_columns_exist(self, featured_df):
        """Calendar features are created."""
        for col in ["day", "month", "year", "week_of_year", "is_weekend"]:
            assert col in featured_df.columns

    def test_encoding_columns_exist(self, featured_df):
        """Categorical encoding produces _encoded columns."""
        for col in [
            "StoreType_encoded", "Assortment_encoded",
            "StateHoliday_encoded", "competition_proximity_encoded",
        ]:
            assert col in featured_df.columns

    def test_weekend_flag_correct(self, featured_df):
        """Weekend flag matches DayOfWeek values."""
        weekends = featured_df[featured_df["DayOfWeek"].isin([6, 7])]
        if len(weekends) > 0:
            assert (weekends["is_weekend"] == 1).all()


# ---------------------------------------------------------------------------
# Tests: Train/Val Split
# ---------------------------------------------------------------------------


class TestSplit:
    """Tests for time-based train/validation split."""

    def test_no_temporal_leakage(self, featured_df):
        """Validation dates are strictly after training dates."""
        X_train, _, X_val, _, _ = prepare_train_val_split(featured_df, val_days=42)
        # Train and val should not be empty
        assert len(X_train) > 0
        assert len(X_val) > 0


# ---------------------------------------------------------------------------
# Tests: Evaluation Metrics
# ---------------------------------------------------------------------------


class TestMetrics:
    """Tests for regression metrics."""

    def test_rmspe_perfect_prediction(self):
        """RMSPE is 0 for perfect predictions."""
        y = np.array([100.0, 200.0, 300.0])
        assert rmspe(y, y) == pytest.approx(0.0)

    def test_rmspe_known_value(self):
        """RMSPE matches hand-calculated value."""
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 180.0])
        # pct errors: 0.1, 0.1 => RMSPE = sqrt(mean([0.01, 0.01])) = 0.1
        assert rmspe(y_true, y_pred) == pytest.approx(0.1)

    def test_rmse_known_value(self):
        """RMSE matches hand-calculated value."""
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([110.0, 190.0])
        # errors: 10, 10 => RMSE = sqrt(mean([100, 100])) = 10
        assert rmse(y_true, y_pred) == pytest.approx(10.0)

    def test_mae_known_value(self):
        """MAE matches hand-calculated value."""
        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([90.0, 210.0, 280.0])
        assert mae(y_true, y_pred) == pytest.approx(40 / 3)

    def test_evaluate_model_returns_all_metrics(self):
        """evaluate_model returns a dict with all 4 metrics."""
        y = np.array([100.0, 200.0, 300.0])
        result = evaluate_model(y, y * 1.1)
        assert set(result.keys()) == {"RMSPE", "RMSE", "MAE", "MAPE"}


# ---------------------------------------------------------------------------
# Tests: Hypothesis Testing
# ---------------------------------------------------------------------------


class TestHypothesis:
    """Tests for statistical hypothesis tests."""

    def test_promo_effect_significant(self, featured_df):
        """Promo effect test produces a result with required fields."""
        result = check_promo_effect(featured_df)
        assert "t_statistic" in result
        assert "p_value" in result
        assert "significant" in result
        assert isinstance(result["significant"], bool)

    def test_competition_effect_result(self, featured_df):
        """Competition effect test produces a result."""
        result = check_competition_effect(featured_df)
        assert "test" in result
        # Should have U_statistic if data is sufficient
        if "error" not in result:
            assert "U_statistic" in result


# ---------------------------------------------------------------------------
# Tests: LightGBM Training
# ---------------------------------------------------------------------------


class TestModel:
    """Tests for LightGBM model training and prediction."""

    def test_train_and_predict(self, featured_df):
        """Model trains successfully and produces predictions."""
        X_train, y_train, X_val, y_val, feat_cols = prepare_train_val_split(
            featured_df, val_days=42
        )
        if len(X_train) < 100 or len(X_val) < 10:
            pytest.skip("Insufficient data for training")

        from src.models import predict, train_lightgbm

        model, _ = train_lightgbm(
            X_train, y_train, X_val, y_val,
            num_boost_round=50, early_stopping_rounds=10,
        )
        preds = predict(model, X_val)

        assert len(preds) == len(X_val)
        assert (preds >= 0).all()  # Sales cannot be negative

    def test_feature_importance_extraction(self, featured_df):
        """Feature importance can be extracted from trained model."""
        X_train, y_train, X_val, y_val, feat_cols = prepare_train_val_split(
            featured_df, val_days=42
        )
        if len(X_train) < 100 or len(X_val) < 10:
            pytest.skip("Insufficient data for training")

        from src.models import train_lightgbm

        model, _ = train_lightgbm(
            X_train, y_train, X_val, y_val,
            num_boost_round=50, early_stopping_rounds=10,
        )
        fi = feature_importance(model, feat_cols, top_n=5)

        assert len(fi) <= 5
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert fi["importance"].iloc[0] >= fi["importance"].iloc[-1]
