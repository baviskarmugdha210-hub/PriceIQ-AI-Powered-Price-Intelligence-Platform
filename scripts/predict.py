import argparse
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor

MODEL = Path("models/price_model.cbm")

CATEGORICAL = [
    "manufacturer", "model", "condition", "cylinders",
    "fuel", "title_status", "transmission", "drive",
    "type", "paint_color", "state", "seller_type",
]

NUMERICAL = [
    "odometer", "image_count", "delivery_available",
    "listing_year", "vehicle_age",
]


def main():
    parser = argparse.ArgumentParser(
        description="Predict a vehicle's estimated market price."
    )

    for field in CATEGORICAL:
        parser.add_argument(f"--{field}", default="unknown")

    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--odometer", type=float, default=None)
    parser.add_argument("--image_count", type=int, default=0)
    parser.add_argument("--delivery_available", type=int, default=0)

    args = parser.parse_args()

    if not MODEL.exists():
        raise FileNotFoundError(
            "Trained model not found. Run scripts/train_model.py first."
        )

    listing_year = pd.Timestamp.now().year

    row = {
        field: str(getattr(args, field)).strip().lower()
        for field in CATEGORICAL
    }

    row.update({
        "odometer": args.odometer,
        "image_count": args.image_count,
        "delivery_available": args.delivery_available,
        "listing_year": listing_year,
        "vehicle_age": listing_year - args.year,
    })

    X = pd.DataFrame([row], columns=CATEGORICAL + NUMERICAL)

    model = CatBoostRegressor()
    model.load_model(str(MODEL))

    prediction = float(model.predict(X)[0])

    print("\nPRICEIQ VEHICLE VALUATION")
    print("-------------------------")
    print(f"Estimated market price: ${prediction:,.2f}")


if __name__ == "__main__":
    main()
