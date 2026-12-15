
import pandas as pd

file_path = "data/processed/vehicles_cleaned.csv"

df = pd.read_csv(file_path)

print("\nCLEANED DATASET VALIDATION")
print("--------------------------")

print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\nPRICE VALIDATION")
print("Missing prices:", df["price"].isna().sum())
print("Zero or negative prices:",
      (df["price"] <= 0).sum())

print("\nPRICE DISTRIBUTION")
print(df["price"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))

print("\nEXPENSIVE VEHICLES")
print("Above $100,000:", (df["price"] > 100000).sum())
print("Above $250,000:", (df["price"] > 250000).sum())
print("Above $500,000:", (df["price"] > 500000).sum())

print("\nMISSING VALUES IN IMPORTANT COLUMNS")
columns = [
    "year", "manufacturer", "model",
    "condition", "fuel", "odometer",
    "transmission", "state"
]

print(df[columns].isna().sum())

print("\nVALIDATION COMPLETED")
 