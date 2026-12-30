
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

DATA = Path("data/processed/vehicles_features.csv")
MODEL = Path("models/price_model.cbm")
REPORT = Path("reports/grouped_model_metrics.txt")

TARGET = "price"


def main():
    print("Loading prepared vehicle data...")
    df = pd.read_csv(DATA, low_memory=False)

    categorical = [
        "manufacturer", "model", "condition", "cylinders",
        "fuel", "title_status", "transmission", "drive",
        "type", "paint_color", "state", "seller_type",
    ]

    numerical = [
        "odometer", "image_count", "delivery_available",
        "vehicle_age", "manufacturer_unknown", "model_unknown",
    ]

    features = categorical + numerical

    X = df[features].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    valid = y.notna() & (y > 0)
    X = X.loc[valid].copy()
    y = y.loc[valid]

    for col in categorical:
        X[col] = X[col].fillna("unknown").astype(str)

    for col in numerical:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Identical feature combinations receive the same group.
    groups = pd.util.hash_pandas_object(
        X, index=False
    )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("\nTraining records:", f"{len(X_train):,}")
    print("Test records:", f"{len(X_test):,}")

    model = CatBoostRegressor()
    model.load_model(str(MODEL))

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results = (
        "PRICEIQ - GROUPED EVALUATION\n"
        f"Training records: {len(X_train):,}\n"
        f"Test records: {len(X_test):,}\n"
        f"MAE: ${mae:,.2f}\n"
        f"RMSE: ${rmse:,.2f}\n"
        f"R-squared: {r2:.4f}\n"
    )

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(results, encoding="utf-8")

    print("\n" + results)
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
