
import pandas as pd
from pathlib import Path

INPUT = Path("data/processed/vehicles_cleaned.csv")
OUTPUT = Path("data/processed/vehicles_features.csv")

CATEGORICAL = [
    "manufacturer", "model", "condition", "cylinders",
    "fuel", "title_status", "transmission", "drive",
    "type", "paint_color", "state", "seller_type",
]

NUMERICAL = [
    "odometer", "image_count", "delivery_available",
]


def main():
    print("Loading cleaned vehicle dataset...")
    df = pd.read_csv(INPUT, low_memory=False)
    original_rows = len(df)

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"])
    df = df[df["price"] > 0].copy()

    posting_date = pd.to_datetime(
        df["posting_date"], errors="coerce", utc=True
    )
    df["listing_year"] = posting_date.dt.year

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["vehicle_age"] = df["listing_year"] - df["year"]

    df.loc[
        (df["vehicle_age"] < 0) | (df["vehicle_age"] > 100),
        "vehicle_age"
    ] = pd.NA

    # Standardize categorical features.
    for column in CATEGORICAL:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace("", pd.NA)
        )

    # Add missing vehicle identity indicators.
    df["manufacturer_unknown"] = (
        df["manufacturer"].isna()
    ).astype("int8")

    df["model_unknown"] = (
        df["model"].isna()
    ).astype("int8")

    df[CATEGORICAL] = df[CATEGORICAL].fillna("unknown")

    for column in NUMERICAL:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    drop_columns = [
        "id", "url", "region", "region_url", "VIN",
        "image_url", "description", "county", "lat", "long",
        "posting_date", "year", "title", "updated_date",
        "address_street", "address_city", "address_state",
        "address_postal_code", "address_country",
        "image_urls", "size", "monthly_payment",
        "other_attributes", "odometer_broken",
        "odometer_rolled_over",
    ]

    df = df.drop(columns=drop_columns, errors="ignore")
    df.to_csv(OUTPUT, index=False)

    print("\nFEATURE PREPARATION COMPLETED")
    print(f"Original records: {original_rows:,}")
    print(f"Prepared records: {len(df):,}")
    print(f"Features: {len(df.columns) - 1}")
    print(f"Unknown manufacturers: {int(df['manufacturer_unknown'].sum()):,}")
    print(f"Unknown models: {int(df['model_unknown'].sum()):,}")
    print(f"Output: {OUTPUT}")
    print("\nPrepared columns:")
    print(df.columns.tolist())


if __name__ == "__main__":
    main()
