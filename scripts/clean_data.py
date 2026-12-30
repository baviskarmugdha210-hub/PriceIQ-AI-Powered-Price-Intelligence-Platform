
import pandas as pd
from pathlib import Path
import re

INPUT = Path("data/raw/vehicles.csv")
OUTPUT = Path("data/processed/vehicles_cleaned.csv")
REVIEW_OUTPUT = Path("reports/cleaning_review.csv")
VIN_AUDIT_OUTPUT = Path("reports/vin_duplicates_removed.csv")

CHUNK_SIZE = 50000

SEQUENTIAL_PRICES = {
    "123456", "1234567", "12345678", "123456789", "987654321",
}

REPEATED_ODOMETERS = {
    "111111", "1111111", "999999", "555555", "1234567", "12345678",
}

VALID_VIN_PATTERN = r"^[A-HJ-NPR-Z0-9]{17}$"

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
    r"|\b\d{3,}\s+.*\b(?:rd|road|st|street|ave|avenue|blvd|drive|dr)\b"
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REVIEW_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
VIN_AUDIT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

for path in [OUTPUT, REVIEW_OUTPUT, VIN_AUDIT_OUTPUT]:
    if path.exists():
        path.unlink()

total_rows = 0
removed_invalid_prices = 0
removed_placeholder_prices = 0
removed_corrupt_listings = 0
recovered_sale_prices = 0
suspicious_odometers = 0
malformed_models = 0
kept_rows_before_vin_dedup = 0

review_records = []
first_chunk = True

for chunk in pd.read_csv(
    INPUT,
    chunksize=CHUNK_SIZE,
    dtype={
        "price": "string",
        "address_postal_code": "string",
        "monthly_payment": "string",
        "id": "string",
        "VIN": "string",
    },
    low_memory=False,
):
    total_rows += len(chunk)

    price = pd.to_numeric(chunk["price"], errors="coerce")
    year = pd.to_numeric(chunk["year"], errors="coerce")
    odometer = pd.to_numeric(chunk["odometer"], errors="coerce")

    manufacturer = chunk["manufacturer"].fillna("").astype(str).str.strip()
    model = chunk["model"].fillna("").astype(str).str.strip()
    description = chunk["description"].fillna("").astype(str)

    # 1. Remove missing, zero and negative prices
    valid_price = price.notna() & (price > 0)
    removed_invalid_prices += int((~valid_price).sum())

    chunk = chunk.loc[valid_price].copy()
    price = price.loc[valid_price]
    year = year.loc[valid_price]
    odometer = odometer.loc[valid_price]
    manufacturer = manufacturer.loc[valid_price]
    model = model.loc[valid_price]
    description = description.loc[valid_price]

    # 2. Recover actual sale prices
    extracted_price = (
        description.str.extract(
            r"Sale Price:\s*[$]?\s*([\d,]+(?:\.\d{1,2})?)",
            flags=re.IGNORECASE,
        )[0]
        .str.replace(",", "", regex=False)
    )

    extracted_price = pd.to_numeric(extracted_price, errors="coerce")

    recover_mask = (
        (price <= 500)
        & extracted_price.notna()
        & (extracted_price > 500)
    )

    recovered_sale_prices += int(recover_mask.sum())
    price.loc[recover_mask] = extracted_price.loc[recover_mask]
    chunk["price"] = price

    # 3. Detect placeholder prices
    price_text = price.astype("int64").astype(str)

    repeated = price_text.str.fullmatch(r"(\d)\1{5,}")
    sequential = price_text.isin(SEQUENTIAL_PRICES)
    extremely_large = price >= 100_000_000

    placeholder = repeated | sequential | extremely_large
    removed_placeholder_prices += int(placeholder.sum())

    # 4. Detect malformed vehicle identity
    dealer_text = model.str.contains(
        MALFORMED_MODEL_PATTERN,
        case=False,
        regex=True,
        na=False,
    )

    missing_identity = manufacturer.eq("") & (model.eq("") | dealer_text)

    # 5. Detect unreliable listings
    dealer_spam = (
        (price == 5_771_710)
        & (year == 2026)
        & manufacturer.eq("")
    )

    unidentified_high_price = (
        (price >= 500_000)
        & (year == 2026)
        & missing_identity
        & (odometer >= 1_000_000)
    )

    extreme_price_and_mileage = (
        (price >= 5_000_000)
        & (odometer >= 1_000_000)
    )

    service_ad = (
        description.str.contains(
            r"not for sale", case=False, regex=True, na=False
        )
        & description.str.contains(
            r"looking for work", case=False, regex=True, na=False
        )
    )

    odometer_text = odometer.fillna(-1).astype("int64").astype(str)
    repeated_mileage = odometer_text.isin(REPEATED_ODOMETERS)

    high_price_fake_mileage = (price >= 500_000) & repeated_mileage

    offer_only = (
        (price >= 500_000)
        & description.str.contains(
            r"make me an offer", case=False, regex=True, na=False
        )
    )

    corrupt_listing = (
        dealer_spam
        | unidentified_high_price
        | extreme_price_and_mileage
        | service_ad
        | high_price_fake_mileage
        | offer_only
    )

    remove_mask = placeholder | corrupt_listing

    removed_corrupt_listings += int(
        (corrupt_listing & ~placeholder).sum()
    )

    chunk = chunk.loc[~remove_mask].copy()

    # 6. Mark suspicious mileage as missing
    odometer = pd.to_numeric(chunk["odometer"], errors="coerce")
    odometer_text = odometer.fillna(-1).astype("int64").astype(str)

    suspicious_odo = odometer_text.isin(REPEATED_ODOMETERS)
    suspicious_odometers += int(suspicious_odo.sum())
    chunk.loc[suspicious_odo, "odometer"] = pd.NA

    # 7. Correct malformed model descriptions
    model = chunk["model"].fillna("").astype(str)

    malformed = model.str.contains(
        MALFORMED_MODEL_PATTERN,
        case=False,
        regex=True,
        na=False,
    )

    malformed_models += int(malformed.sum())
    chunk.loc[malformed, "model"] = pd.NA

    # 8. Collect expensive listings for manual review
    expensive = pd.to_numeric(chunk["price"], errors="coerce") > 500_000

    review_columns = [
        "id", "price", "year", "manufacturer",
        "model", "odometer", "state",
    ]

    available_columns = [
        col for col in review_columns if col in chunk.columns
    ]

    if expensive.any():
        review = chunk.loc[expensive, available_columns].copy()
        review["review_reason"] = (
            "Price above $500,000 - verify listing"
        )
        review_records.append(review)

    # 9. Save cleaned chunk
    kept_rows_before_vin_dedup += len(chunk)

    chunk.to_csv(
        OUTPUT,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
    )

    first_chunk = False

# 10. Global VIN deduplication across all chunks
df = pd.read_csv(
    OUTPUT,
    dtype={"VIN": "string", "id": "string"},
    low_memory=False,
)

vin = df["VIN"].fillna("").astype(str).str.strip().str.upper()
valid_vin = vin.str.fullmatch(VALID_VIN_PATTERN, na=False)

df["_vin_normalized"] = vin
df["_valid_vin"] = valid_vin

# Parse dates for chronological ordering
for date_column in ["posting_date", "updated_date"]:
    if date_column in df.columns:
        df[f"_{date_column}"] = pd.to_datetime(
            df[date_column],
            errors="coerce",
            utc=True,
        )
    else:
        df[f"_{date_column}"] = pd.NaT

# Only valid VIN rows participate in deduplication.
valid_records = df.loc[df["_valid_vin"]].copy()
invalid_records = df.loc[~df["_valid_vin"]].copy()

valid_records = valid_records.sort_values(
    by=["_posting_date", "_updated_date", "id"],
    ascending=True,
    na_position="first",
    kind="mergesort",
)

duplicate_mask = valid_records.duplicated(
    subset="_vin_normalized",
    keep="last",
)

removed_vin_duplicates = valid_records.loc[duplicate_mask].copy()
deduplicated_valid = valid_records.loc[~duplicate_mask].copy()

# Save removed records as an audit file
removed_vin_duplicates = removed_vin_duplicates.drop(
    columns=[
        "_vin_normalized", "_valid_vin",
        "_posting_date", "_updated_date",
    ],
    errors="ignore",
)

removed_vin_duplicates.to_csv(VIN_AUDIT_OUTPUT, index=False)

# Combine retained valid VIN records with all invalid/missing VIN records
final_df = pd.concat(
    [deduplicated_valid, invalid_records],
    ignore_index=True,
)

final_df = final_df.drop(
    columns=[
        "_vin_normalized", "_valid_vin",
        "_posting_date", "_updated_date",
    ],
    errors="ignore",
)

final_df.to_csv(OUTPUT, index=False)

# 11. Save manual review report
if review_records:
    review_df = pd.concat(review_records, ignore_index=True)
else:
    review_df = pd.DataFrame()

review_df.to_csv(REVIEW_OUTPUT, index=False)

# 12. Final summary
print("\nPRICEIQ DATA CLEANING SUMMARY")
print("=" * 45)

print(f"Original rows: {total_rows:,}")
print(f"Removed invalid prices: {removed_invalid_prices:,}")
print(f"Recovered actual sale prices: {recovered_sale_prices:,}")
print(f"Removed placeholder prices: {removed_placeholder_prices:,}")
print(f"Removed corrupted listings: {removed_corrupt_listings:,}")
print(f"Suspicious odometers marked missing: {suspicious_odometers:,}")
print(f"Malformed models marked missing: {malformed_models:,}")
print(f"Rows before VIN deduplication: {kept_rows_before_vin_dedup:,}")
print(f"Valid VIN duplicates removed: {len(removed_vin_duplicates):,}")
print(f"Rows retained after VIN deduplication: {len(final_df):,}")
print(f"Missing/invalid VIN rows retained: {len(invalid_records):,}")
print(f"Expensive listings requiring review: {len(review_df):,}")

print(f"\nCleaned dataset: {OUTPUT}")
print(f"Manual review report: {REVIEW_OUTPUT}")
print(f"VIN duplicate audit: {VIN_AUDIT_OUTPUT}")
print("\nOriginal raw dataset was not modified.")
