
import pandas as pd

file_path = "data/raw/vehicles.csv"
chunksize = 50000

price_data = []
top_listings = []
invalid_prices = 0
non_numeric_prices = 0
total_rows = 0

for chunk in pd.read_csv(
    file_path,
    chunksize=chunksize,
    dtype={"price": "str"}
):
    total_rows += len(chunk)

    prices = pd.to_numeric(chunk["price"], errors="coerce")

    non_numeric_prices += prices.isna().sum()
    invalid_prices += (prices <= 0).sum()

    valid = prices[prices > 0].dropna()
    price_data.append(valid)

    # Keep details of expensive listings
    chunk["price_numeric"] = prices

    top_listings.append(
        chunk.nlargest(20, "price_numeric")[
            ["price_numeric", "year", "manufacturer",
             "model", "odometer", "state"]
        ]
    )

# Combine price values (only one column, not the full dataset)
all_prices = pd.concat(price_data, ignore_index=True)

# Calculate price percentiles
percentiles = all_prices.quantile(
    [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
)

top_20 = (
    pd.concat(top_listings)
    .nlargest(20, "price_numeric")
)

with open("reports/price_analysis.txt", "w", encoding="utf-8") as f:

    f.write(f"Total records: {total_rows}\n")
    f.write(f"Non-numeric/missing prices: {non_numeric_prices}\n")
    f.write(f"Zero or negative prices: {invalid_prices}\n")
    f.write(f"Valid positive prices: {len(all_prices)}\n")

    f.write("\nPRICE PERCENTILES:\n")
    f.write(percentiles.to_string())

    f.write("\n\nMOST EXPENSIVE 20 LISTINGS:\n")
    f.write(top_20.to_string(index=False))

print("Price analysis completed!")
print("Open reports/price_analysis.txt")
