
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = "data/raw/vehicles.csv"
price_data = []

for chunk in pd.read_csv(
    file_path,
    chunksize=50000,
    dtype={"price": "str"}
):
    prices = pd.to_numeric(
        chunk["price"], errors="coerce"
    )

    # Remove only zero and negative prices
    prices = prices[prices > 0].dropna()
    price_data.append(prices)

prices = pd.concat(price_data, ignore_index=True)

# Log-scale price distribution
bins = np.logspace(
    np.log10(prices.min()),
    np.log10(prices.max()),
    60
)

plt.figure(figsize=(10, 5))
plt.hist(prices, bins=bins, edgecolor="black")
plt.xscale("log")
plt.title("Vehicle Price Distribution")
plt.xlabel("Price ($) - Log Scale")
plt.ylabel("Number of Listings")
plt.tight_layout()
plt.savefig("reports/figures/price_distribution.png")
plt.close()

# Log-scale boxplot
plt.figure(figsize=(10, 3))
plt.boxplot(prices, vert=False)
plt.xscale("log")
plt.title("Vehicle Price Boxplot")
plt.xlabel("Price ($) - Log Scale")
plt.tight_layout()
plt.savefig("reports/figures/price_boxplot.png")
plt.close()

print("Price graphs generated successfully!")
print(f"Listings retained: {len(prices)}")
print(f"Minimum price: ${prices.min():,.2f}")
print(f"Maximum price: ${prices.max():,.2f}")
