
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

TEST_DATA = Path("data/processed/test_features.csv")
PREDICTIONS = Path("reports/price_predictions.csv")
REPORT = Path("reports/price_error_analysis.txt")
SEGMENTS = Path("reports/price_error_by_segment.csv")


def main():
    test = pd.read_csv(TEST_DATA)
    predictions = pd.read_csv(PREDICTIONS)

    df = test.reset_index(drop=True).copy()
    df["predicted_price"] = predictions["predicted_price"].values
    df["error"] = df["predicted_price"] - df["price"]
    df["absolute_error"] = df["error"].abs()
    df["absolute_percentage_error"] = (
        df["absolute_error"] / df["price"].clip(lower=1) * 100
    )

    df["price_segment"] = pd.cut(
        df["price"],
        bins=[0, 5000, 10000, 20000, 50000, 100000, float("inf")],
        labels=["Under $5k", "$5k-$10k", "$10k-$20k",
                "$20k-$50k", "$50k-$100k", "Over $100k"]
    )

    segments = df.groupby("price_segment", observed=True).apply(
        lambda g: pd.Series({
            "records": len(g),
            "MAE": mean_absolute_error(g["price"], g["predicted_price"]),
            "RMSE": mean_squared_error(
                g["price"], g["predicted_price"]
            ) ** 0.5
        }),
        include_groups=False
    ).reset_index()

    high_value = df[df["price"] > 100000].nlargest(
        25, "absolute_error"
    )

    manufacturer = df.groupby("manufacturer").apply(
        lambda g: pd.Series({
            "records": len(g),
            "MAE": g["absolute_error"].mean()
        }),
        include_groups=False
    ).query("records >= 30").sort_values(
        "MAE", ascending=False
    ).head(15)

    report = [
        "PRICEIQ - EXTENDED ERROR ANALYSIS",
        "=================================",
        f"Test records: {len(df):,}",
        f"Overall MAE: ${df['absolute_error'].mean():,.2f}",
        f"Overpredictions: {(df['error'] > 0).sum():,}",
        f"Underpredictions: {(df['error'] < 0).sum():,}",
        "",
        "ERROR BY PRICE SEGMENT",
        segments.to_string(index=False),
        "",
        "HIGHEST ERROR MANUFACTURERS (MINIMUM 30 RECORDS)",
        manufacturer.to_string(),
        "",
        "TOP 25 HIGH-VALUE VEHICLE ERRORS",
        high_value[
            ["manufacturer", "model", "price", "predicted_price",
             "error", "vehicle_age"]
        ].to_string(index=False)
    ]

    SEGMENTS.parent.mkdir(parents=True, exist_ok=True)
    segments.to_csv(SEGMENTS, index=False)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
