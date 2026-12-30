from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor, Pool

DATA = Path("data/processed/vehicles_features.csv")
MODEL = Path("models/price_model.cbm")
TEST_DATA = Path("data/processed/test_features.csv")

TARGET = "price"

CATEGORICAL = [
    "manufacturer", "model", "condition", "cylinders",
    "fuel", "title_status", "transmission", "drive",
    "type", "paint_color", "state", "seller_type",
]

NUMERICAL = [
    "odometer", "image_count", "delivery_available",
    "vehicle_age", "manufacturer_unknown", "model_unknown",
]


def main():
    print("Loading prepared vehicle data...")
    df = pd.read_csv(DATA, low_memory=False)

    features = CATEGORICAL + NUMERICAL
    X = df[features].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")

    valid = y.notna() & (y > 0)
    X = X.loc[valid].copy()
    y = y.loc[valid]

    for column in CATEGORICAL:
        X[column] = X[column].fillna("unknown").astype(str)

    for column in NUMERICAL:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.125, random_state=42
    )

    train_pool = Pool(
        X_train, y_train, cat_features=CATEGORICAL
    )
    val_pool = Pool(
        X_val, y_val, cat_features=CATEGORICAL
    )

    model = CatBoostRegressor(
        iterations=1200,
        depth=8,
        learning_rate=0.05,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=42,
        verbose=100,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    print("\nTraining CatBoost regression model...")
    model.fit(train_pool, eval_set=val_pool)

    MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL))

    test_output = X_test.copy()
    test_output[TARGET] = y_test
    TEST_DATA.parent.mkdir(parents=True, exist_ok=True)
    test_output.to_csv(TEST_DATA, index=False)

    print("\nTRAINING COMPLETED")
    print("Training records:", f"{len(X_train):,}")
    print("Validation records:", f"{len(X_val):,}")
    print("Test records:", f"{len(X_test):,}")
    print("Best iteration:", model.best_iteration_)
    print("Model saved:", MODEL)
    print("Test data saved:", TEST_DATA)


if __name__ == "__main__":
    main()


