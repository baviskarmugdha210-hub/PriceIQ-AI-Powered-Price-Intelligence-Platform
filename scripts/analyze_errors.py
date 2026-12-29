from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

TEST_DATA = Path("data/processed/test_features.csv")
PREDICTIONS = Path("reports/price_predictions.csv")

REPORT = Path("reports/price_error_analysis.txt")
SEGMENTS = Path("reports/price_error_by_segment.csv")


def main():
    actual = pd.read_csv(TEST_DATA, usecols=["price"])["price"]
    predictions = pd.read_csv(PREDICTIONS)

    df = predictions.copy()
    df["error"] = df["predicted_price"] - actual
    df["absolute_percentage_error"] = (
        df["error"].abs() / actual.clip(lower=1)
    ) * 100

    df["price_segment"] = pd.cut(
        actual,
        bins=[0, 5000, 10000, 20000, 50000, 100000, float("inf")],
        labels=[
            "Under $5k",
            "$5k-$10k",
            "$10k-$20k",
            "$20k-$50k",
            "$50k-$100k",
            "Over $100k",
        ],
    )

    segment_results = []

    for segment, group in df.groupby("price_segment", observed=True):
        segment_results.append({
            "price_segment": str(segment),
            "records": len(group),
            "MAE": mean_absolute_error(
                group["actual_price"], group["predicted_price"]
            ),
            "RMSE": mean_squared_error(
                group["actual_price"], group["predicted_price"]
            ) ** 0.5,
            "MAPE_percent": group["absolute_percentage_error"].mean(),
        })

    segments = pd.DataFrame(segment_results)
    SEGMENTS.parent.mkdir(parents=True, exist_ok=True)
    segments.to_csv(SEGMENTS, index=False)

    largest_errors = df.nlargest(20, "absolute_error")

    overpredictions = (df["error"] > 0).sum()
    underpredictions = (df["error"] < 0).sum()

    report = [
        "PRICEIQ - PREDICTION ERROR ANALYSIS",
        "===================================",
        f"Test records: {len(df):,}",
        f"Overpredictions: {overpredictions:,}",
        f"Underpredictions: {underpredictions:,}",
        f"Median absolute error: ${df['absolute_error'].median():,.2f}",
        f"90th percentile absolute error: ${df['absolute_error'].quantile(0.90):,.2f}",
        f"95th percentile absolute error: ${df['absolute_error'].quantile(0.95):,.2f}",
        "",
        "ERROR BY PRICE SEGMENT",
        "----------------------",
        segments.to_string(index=False),
        "",
        "20 LARGEST PREDICTION ERRORS",
        "----------------------------",
        largest_errors[
            ["actual_price", "predicted_price", "error", "absolute_error"]
        ].to_string(index=False),
    ]

    REPORT.write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))
    print(f"\nReport saved: {REPORT}")
    print(f"Segment analysis saved: {SEGMENTS}")


if __name__ == "__main__":
    main()
