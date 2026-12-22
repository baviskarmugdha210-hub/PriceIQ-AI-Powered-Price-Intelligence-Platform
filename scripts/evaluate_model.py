from pathlib import Path
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

MODEL = Path("models/price_model.cbm")
TEST_DATA = Path("data/processed/test_features.csv")
REPORT = Path("reports/model_metrics.txt")
PREDICTIONS = Path("reports/price_predictions.csv")

def main():
    if not MODEL.exists() or not TEST_DATA.exists():
        raise FileNotFoundError(
            "Run scripts/train_model.py before evaluation."
        )

    df = pd.read_csv(TEST_DATA, low_memory=False)
    X = df.drop(columns=["price"])
    y = df["price"]

    model = CatBoostRegressor()
    model.load_model(str(MODEL))

    predictions = model.predict(X)

    mae = mean_absolute_error(y, predictions)
    rmse = mean_squared_error(y, predictions) ** 0.5
    r2 = r2_score(y, predictions)

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    results = (
        "PRICEIQ MODEL EVALUATION\n"
        "------------------------\n"
        f"Test records: {len(y):,}\n"
        f"MAE: ${mae:,.2f}\n"
        f"RMSE: ${rmse:,.2f}\n"
        f"R-squared: {r2:.4f}\n"
    )

    REPORT.write_text(results, encoding="utf-8")

    pd.DataFrame({
        "actual_price": y,
        "predicted_price": predictions,
        "absolute_error": (y - predictions).abs(),
    }).to_csv(PREDICTIONS, index=False)

    print(results)
    print("Metrics saved:", REPORT)
    print("Predictions saved:", PREDICTIONS)


if __name__ == "__main__":
    main()
