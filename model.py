"""Exploratory model for estimating professional soccer player market value.

This script was prepared for a PSYC 540 engineering psychology class project.
It uses gameplay, demographic, league, team, and position features to predict
player market value with a linear regression baseline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/final_ML_data.csv")
RESULTS_DIR = Path("results")
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"
METRICS_PATH = RESULTS_DIR / "metrics.txt"
OLS_SUMMARY_PATH = RESULTS_DIR / "ols_summary.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLUMNS = [
    "Nation",
    "Position",
    "Squad",
    "Competition",
    "Age",
    "MP",
    "Starts",
    "Min",
    "Gls",
    "Ast",
    "xG",
    "xAG",
]
TARGET_COLUMN = "Market_Values"


def load_data(path: Path) -> pd.DataFrame:
    """Load the modeling dataset and fail early on missing required fields."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    missing_values = df[required_columns].isna().sum()
    missing_values = missing_values[missing_values > 0]
    if not missing_values.empty:
        raise ValueError(
            "Input data contains missing values in modeling columns:\n"
            f"{missing_values.to_string()}"
        )

    if (df[TARGET_COLUMN] <= 0).any():
        raise ValueError("Market values must be positive before log transform.")

    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the regression design matrix and log-transformed target."""
    predictors = df[FEATURE_COLUMNS]
    x = pd.get_dummies(predictors, drop_first=True)
    y_log = np.log(df[TARGET_COLUMN])
    return x, y_log


def evaluate(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate metrics on the original market-value scale."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": mean_squared_error(y_true, y_pred, squared=False),
        "r2": r2_score(y_true, y_pred),
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)
    x, y_log = build_features(df)

    x_train, x_test, y_train_log, y_test_log = train_test_split(
        x,
        y_log,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model = LinearRegression()
    model.fit(x_train, y_train_log)

    test_predictions = np.exp(model.predict(x_test))
    all_predictions = np.exp(model.predict(x))
    y_test = np.exp(y_test_log)

    metrics = evaluate(y_test, test_predictions)

    predictions = df.copy()
    predictions["Predicted_Market_Value"] = all_predictions
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        file.write("Linear regression baseline\n")
        file.write(f"Dataset rows: {len(df)}\n")
        file.write(f"Feature columns after one-hot encoding: {x.shape[1]}\n")
        file.write(f"Test size: {TEST_SIZE:.0%}\n")
        file.write(f"Random state: {RANDOM_STATE}\n\n")
        file.write(f"Mean absolute error: {metrics['mae']:.4f}\n")
        file.write(f"Root mean squared error: {metrics['rmse']:.4f}\n")
        file.write(f"R-squared: {metrics['r2']:.4f}\n")

    ols_model = sm.OLS(y_train_log, sm.add_constant(x_train)).fit()
    OLS_SUMMARY_PATH.write_text(ols_model.summary().as_text(), encoding="utf-8")

    print(METRICS_PATH.read_text(encoding="utf-8"))
    print(f"Wrote predictions to {PREDICTIONS_PATH}")
    print(f"Wrote OLS summary to {OLS_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
