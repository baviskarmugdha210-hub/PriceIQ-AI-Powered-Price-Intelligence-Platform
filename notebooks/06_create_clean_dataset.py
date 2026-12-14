
import pandas as pd
from pathlib import Path

INPUT = Path("data/raw/vehicles.csv")
OUTPUT = Path("data/processed/vehicles_cleaned.csv")
REVIEW_OUTPUT = Path("reports/cleaning_manual_review.csv")

CHUNK_SIZE = 50000

# Obvious placeholder prices
SEQUENTIAL_PRICES = {
    "123456",
    "1234567",
    "12345678",
    "123456789",
    "987654321",
}

REPEATED_ODOMETERS = {
    "111111",
    "999999",
    "555555",
    "1234567",
    "12345678",
}

# Model field contains dealer information, not a vehicle model.
MALFORMED_MODEL_PATTERN = (
    r"karz\s+n\s+more"
    r"|for\s+over\s+\d+"
    r"|\bsuite\b"
    r"|\bhours\b"
    r"|\blongview\b"
    r"|\btelegraph\b"
    r"|\bphone\b"
    r"|\bcall\b"
    r"|\bwww\b"
    r"|\bhttps?://"
    r"|\b\d{10}\b"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REVIEW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    OUTPUT.unlink()

if REVIEW_OUTPUT.exists():
    REVIEW_OUTPUT.unlink()

total_rows = 0
removed_invalid_prices = 0
removed_placeholder_prices = 0
removed_corrupt_listings = 0
suspicious_odometers = 0
malformed_models = 0
kept_rows = 0

review_records = []
first_chunk = True

for chunk in pd.read_csv(
    INPUT,
    chunksize=CHUNK_SIZE,
    dtype={
        "price": "string",
        "address_postal_code": "string",
        "monthly_payment": "string",
    },
    low_memory=False,
):
    total_rows += len(chunk)

    price = pd.to_numeric(chunk["price"], errors="coerce")
    year = pd.to_numeric(chunk["year"], errors="coerce")
    odometer = pd.to_numeric(chunk["odometer"], errors="coerce")

    manufacturer = chunk["manufacturer"].fillna("").astype(str).str.strip()
    model = chunk["model"].fillna("").astype(str).str.strip()

    # -------------------------------------------------
    # 1. Remove missing, zero and negative prices
    # -------------------------------------------------
    valid_price = price.notna() & (price > 0)

    removed_invalid_prices += int((~valid_price).sum())

    chunk = chunk.loc[valid_price].copy()
    price = price.loc[valid_price]
    year = year.loc[valid_price]
    odometer = odometer.loc[valid_price]
    manufacturer = manufacturer.loc[valid_price]
    model = model.loc[valid_price]

    # -------------------------------------------------
    # 2. Detect obvious placeholder prices
    # -------------------------------------------------
    price_text = price.astype("int64").astype(str)

    repeated = price_text.str.fullmatch(r"(\d)\1{5,}")
    sequential = price_text.isin(SEQUENTIAL_PRICES)

    # Prices above $100 million are treated as corrupted.
    # Genuine luxury and collector cars remain unaffected.
    extremely_large = price >= 100_000_000

    placeholder = repeated | sequential | extremely_large

    removed_placeholder_prices += int(placeholder.sum())

    # -------------------------------------------------
    # 3. Detect clearly corrupted vehicle listings
    # -------------------------------------------------
    missing_identity = (
        manufacturer.eq("") & model.eq("")
    )

    dealer_text = model.str.contains(
        MALFORMED_MODEL_PATTERN,
        case=False,
        regex=True,
        na=False,
    )

    # Repeated malformed dealer listing
    dealer_spam = (
        (price == 5_771_710)
        & (year == 2026)
        & (manufacturer.eq(""))
    )

    # Missing vehicle identity + extreme mileage + high price
    unidentified_high_price = (
        (price >= 500_000)
        & (year == 2026)
        & missing_identity
        & (odometer >= 1_000_000)
    )

    # Implausible combination of extremely high price and mileage
    extreme_price_and_mileage = (
        (price >= 5_000_000)
        & (odometer >= 1_000_000)
    )

    corrupt_listing = (
        dealer_spam
        | unidentified_high_price
        | extreme_price_and_mileage
    )

    remove_mask = placeholder | corrupt_listing

    removed_corrupt_listings += int(
        (corrupt_listing & ~placeholder).sum()
    )

    chunk = chunk.loc[~remove_mask].copy()

    # Recalculate values after filtering
    price = pd.to_numeric(chunk["price"], errors="coerce")
    odometer = pd.to_numeric(chunk["odometer"], errors="coerce")

    # -------------------------------------------------
    # 4. Flag suspicious odometer readings
    # -------------------------------------------------
    odometer_text = (
        odometer.fillna(-1).astype("int64").astype(str)
    )

    suspicious_odo = odometer_text.isin(REPEATED_ODOMETERS)

    suspicious_odometers += int(suspicious_odo.sum())

    # Retain the listing, but remove suspicious mileage
    chunk.loc[suspicious_odo, "odometer"] = pd.NA

    # -------------------------------------------------
    # 5. Correct malformed model descriptions
    # -------------------------------------------------
    model = chunk["model"].fillna("").astype(str)

    malformed = model.str.contains(
        MALFORMED_MODEL_PATTERN,
        case=False,
        regex=True,
        na=False,
    )

    malformed_models += int(malformed.sum())

    # Preserve listing, remove only misleading model text
    chunk.loc[malformed, "model"] = pd.NA

    # -------------------------------------------------
    # 6. Collect expensive listings for manual review
    # -------------------------------------------------
    expensive = chunk["price"].astype(float) > 500_000

    review_columns = [
        "id",
        "price",
        "year",
        "manufacturer",
        "model",
        "odometer",
        "state",
    ]

    available_columns = [
        col for col in review_columns if col in chunk.columns
    ]

    if expensive.any():
        review = chunk.loc[
            expensive, available_columns
        ].copy()

        review["review_reason"] = (
            "Price above $500,000 - verify listing"
        )

        review_records.append(review)

    # -------------------------------------------------
    # 7. Save cleaned chunk
    # -------------------------------------------------
    kept_rows += len(chunk)

    chunk.to_csv(
        OUTPUT,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
    )

    first_chunk = False

# -------------------------------------------------
# 8. Save manual review report
# -------------------------------------------------
if review_records:
    review_df = pd.concat(review_records, ignore_index=True)
    review_df.to_csv(REVIEW_OUTPUT, index=False)
else:
    review_df = pd.DataFrame()
    review_df.to_csv(REVIEW_OUTPUT, index=False)

# -------------------------------------------------
# 9. Final summary
# -------------------------------------------------
print("\nPRICEIQ DATA CLEANING SUMMARY")
print("=" * 45)

print(f"Original rows: {total_rows:,}")
print(f"Removed invalid prices: {removed_invalid_prices:,}")
print(f"Removed placeholder prices: {removed_placeholder_prices:,}")
print(f"Removed corrupted listings: {removed_corrupt_listings:,}")
print(f"Suspicious odometers marked missing: {suspicious_odometers:,}")
print(f"Malformed models marked missing: {malformed_models:,}")
print(f"Rows retained: {kept_rows:,}")

print(f"\nExpensive listings requiring review: {len(review_df):,}")

print(f"\nCleaned dataset: {OUTPUT}")
print(f"Manual review report: {REVIEW_OUTPUT}")

print("\nOriginal raw dataset was not modified.")
