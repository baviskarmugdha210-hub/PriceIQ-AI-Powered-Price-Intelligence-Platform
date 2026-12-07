import pandas as pd

df = pd.read_csv("reports/price_review_candidates.csv")

print("\nSUSPICIOUS PRICE LISTINGS")
print("-------------------------")

suspicious = df[
    df["review_reason"].str.contains(
        "suspicious_price_pattern",
        na=False
    )
]

print(suspicious[
    ["price", "year", "manufacturer", "model", "odometer"]
].to_string(index=False))

print("\nPOSSIBLE MALFORMED MODELS")
print("-------------------------")

malformed = df[
    df["review_reason"].str.contains(
        "possible_malformed_model",
        na=False
    )
]

print(malformed[
    ["price", "year", "manufacturer", "model", "odometer"]
].to_string(index=False))