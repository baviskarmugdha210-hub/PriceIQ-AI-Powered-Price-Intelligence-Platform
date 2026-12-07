
import pandas as pd

INPUT_FILE = "data/processed/vehicles_cleaned.csv"
OUTPUT_FILE = "reports/remaining_expensive_listings.csv"

# Load cleaned dataset
df = pd.read_csv(INPUT_FILE)

# Select listings above $500,000
expensive = df[df["price"] > 500000].copy()

# Sort from highest to lowest price
expensive = expensive.sort_values(
    by="price",
    ascending=False
)

columns = [
    "id",
    "price",
    "year",
    "manufacturer",
    "model",
    "odometer",
    "state"
]

print("\nREMAINING EXPENSIVE LISTINGS")
print("=" * 70)

print(
    expensive[columns].to_string(index=False)
)

print("\nPRICE SUMMARY")
print("=" * 70)

print(f"Total listings above $500,000: {len(expensive):,}")
print(
    f"Listings above $1 million: "
    f"{(expensive['price'] > 1000000).sum():,}"
)
print(
    f"Listings above $5 million: "
    f"{(expensive['price'] > 5000000).sum():,}"
)

print("\nTOP 10 PRICES")
print("=" * 70)

print(
    expensive[columns]
    .head(10)
    .to_string(index=False)
)

# Save all expensive listings for review
expensive[columns].to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nInspection completed!")
print(f"Report saved to: {OUTPUT_FILE}")
print("No dataset records were modified.")
