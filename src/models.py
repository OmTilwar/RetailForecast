"""
LightGBM model training for retail demand forecasting.

LightGBM is the industry-standard gradient boosting framework for
tabular retail forecasting at scale (used by top Kaggle solutions
and production systems at major retailers).
"""

from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd


# Default hyperparameters — tuned for retail sales forecasting
DEFAULT_PARAMS: Dict[str, Any] = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "num_leaves": 127,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_child_samples": 20,
    "verbose": -1,
}


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: Optional[Dict[str, Any]] = None,
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
) -> Tuple[lgb.Booster, Dict[str, float]]:
    """
    Train a LightGBM model with early stopping.

    Args:
        X_train: Training features.
        y_train: Training target (Sales).
        X_val: Validation features.
        y_val: Validation target.
        params: LightGBM parameters. Defaults to DEFAULT_PARAMS.
        num_boost_round: Maximum number of boosting iterations.
        early_stopping_rounds: Stop if val metric doesn't improve for N rounds.

    Returns:
        (trained_model, training_log) tuple.
    """
    params = params or DEFAULT_PARAMS.copy()

    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=callbacks,
    )

    print(
        f"[models] LightGBM trained: {model.best_iteration} iterations, "
        f"best val RMSE = {model.best_score['val']['rmse']:.2f}"
    )

    return model, {"best_iteration": model.best_iteration}


def predict(model: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    """Generate predictions from a trained LightGBM model."""
    preds = model.predict(X, num_iteration=model.best_iteration)
    # Clip negative predictions to 0 (sales cannot be negative)
    return np.clip(preds, 0, None)
