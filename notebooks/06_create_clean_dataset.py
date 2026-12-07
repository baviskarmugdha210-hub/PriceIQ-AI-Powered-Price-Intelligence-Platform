
import pandas as pd
from pathlib import Path

INPUT = Path("data/raw/vehicles.csv")
OUTPUT = Path("data/processed/vehicles_cleaned.csv")

CHUNK_SIZE = 50000

# Obvious placeholder price patterns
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

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if OUTPUT.exists():
    OUTPUT.unlink()

total_rows = 0
removed_invalid_prices = 0
removed_placeholder_prices = 0
suspicious_odometers = 0
malformed_models = 0
kept_rows = 0

first_chunk = True

for chunk in pd.read_csv(
    INPUT,
    chunksize=CHUNK_SIZE,
    dtype={
        "price": "string",
        "address_postal_code": "string",
        "monthly_payment": "string",
    },
):
    total_rows += len(chunk)

    price = pd.to_numeric(chunk["price"], errors="coerce")

    # Remove missing, zero and negative prices
    valid_price = price.notna() & (price > 0)
    removed_invalid_prices += int((~valid_price).sum())

    chunk = chunk.loc[valid_price].copy()
    price = price.loc[valid_price]

    price_text = (
        price.astype("int64").astype(str)
    )

    # Detect repeated-digit placeholder prices
    repeated = price_text.str.fullmatch(r"(\d)\1{5,}")

    # Detect sequential placeholders and extremely large corrupt values
    sequential = price_text.isin(SEQUENTIAL_PRICES)
    extremely_large = price >= 1_000_000_000

    placeholder = repeated | sequential | extremely_large

    removed_placeholder_prices += int(placeholder.sum())

    chunk = chunk.loc[~placeholder].copy()

    # Convert price to numeric
    chunk["price"] = pd.to_numeric(
        chunk["price"], errors="coerce"
    )

    # Flag suspicious odometer readings
    odometer = pd.to_numeric(
        chunk["odometer"], errors="coerce"
    )

    odometer_text = odometer.fillna(-1).astype("int64").astype(str)

    suspicious_odo = (
        odometer_text.isin(REPEATED_ODOMETERS)
    )

    suspicious_odometers += int(suspicious_odo.sum())

    # Keep the vehicle, but don't use the suspicious mileage
    chunk.loc[suspicious_odo, "odometer"] = pd.NA

    # Identify malformed model descriptions
    model = chunk["model"].fillna("").astype(str)

    malformed = model.str.contains(
        r"\b(inc|suite|hours|longview|telegraph|phone|call|www|http)\b",
        case=False,
        regex=True,
    )

    malformed_models += int(malformed.sum())

    # Preserve the listing but remove misleading model text
    chunk.loc[malformed, "model"] = pd.NA

    kept_rows += len(chunk)

    chunk.to_csv(
        OUTPUT,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False,
    )

    first_chunk = False

print("\nDATA CLEANING SUMMARY")
print("---------------------")
print(f"Original rows: {total_rows:,}")
print(f"Removed invalid prices: {removed_invalid_prices:,}")
print(f"Removed placeholder prices: {removed_placeholder_prices:,}")
print(f"Suspicious odometers marked missing: {suspicious_odometers:,}")
print(f"Malformed models marked missing: {malformed_models:,}")
print(f"Rows retained: {kept_rows:,}")

print(f"\nCleaned dataset saved to: {OUTPUT}")
print("Original dataset was not modified.")
