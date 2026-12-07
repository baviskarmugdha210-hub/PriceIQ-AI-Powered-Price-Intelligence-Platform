
import pandas as pd

file_path = "data/raw/vehicles.csv"
chunksize = 50000

missing = {}
seen_ids = set()
duplicate_ids = 0
total_rows = 0

price_sum = 0.0
price_count = 0
price_min = float("inf")
price_max = 0.0

for chunk in pd.read_csv(
    file_path,
    chunksize=chunksize,
    dtype={"price": "str"}
):

    total_rows += len(chunk)

    # Missing value analysis
    for col, count in chunk.isna().sum().items():
        missing[col] = missing.get(col, 0) + count

    # Duplicate ID analysis
    for value in chunk["id"].dropna():
        if value in seen_ids:
            duplicate_ids += 1
        else:
            seen_ids.add(value)

    # Convert price safely to numeric
    prices = pd.to_numeric(chunk["price"], errors="coerce")
    prices = prices[prices > 0].dropna()

    if not prices.empty:
        price_sum += prices.sum()
        price_count += len(prices)
        price_min = min(price_min, prices.min())
        price_max = max(price_max, prices.max())

# Save report
with open("reports/eda_quality_report.txt", "w", encoding="utf-8") as f:

    f.write(f"TOTAL RECORDS: {total_rows}\n")
    f.write(f"DUPLICATE IDs: {duplicate_ids}\n")

    f.write("\nMISSING VALUES:\n")

    for col, count in sorted(
        missing.items(), key=lambda x: x[1], reverse=True
    ):
        percentage = count / total_rows * 100
        f.write(f"{col}: {count} ({percentage:.2f}%)\n")

    f.write("\nPRICE ANALYSIS:\n")
    f.write(f"Valid prices: {price_count}\n")

    if price_count:
        f.write(f"Minimum price: {price_min}\n")
        f.write(f"Maximum price: {price_max}\n")
        f.write(f"Average price: {price_sum / price_count:.2f}\n")

print("EDA quality report generated successfully!")
print("Open reports/eda_quality_report.txt")
