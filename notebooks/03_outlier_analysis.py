import pandas as pd
import re

file_path = "data/raw/vehicles.csv"
chunksize = 50000

review_list = []

def is_suspicious_price(value):
    if pd.isna(value):
        return False

    number = str(int(value))

    # Repeated digits: 111111, 9999999, etc.
    if len(number) >= 6 and len(set(number)) == 1:
        return True

    # Sequential placeholder values
    if number in ["123456", "1234567", "12345678",
                  "123456789", "987654321"]:
        return True

    # Extremely large prices
    if value >= 100000000:
        return True

    return False


for chunk in pd.read_csv(
    file_path,
    chunksize=chunksize,
    dtype={
        "price": "str",
        "year": "str",
        "manufacturer": "str",
        "model": "str",
        "odometer": "str",
        "state": "str"
    }
):
    chunk["price_num"] = pd.to_numeric(
        chunk["price"], errors="coerce"
    )

    chunk["odometer_num"] = pd.to_numeric(
        chunk["odometer"], errors="coerce"
    )

    reasons = [[] for _ in range(len(chunk))]

    for i, (_, row) in enumerate(chunk.iterrows()):
        price = row["price_num"]
        model = str(row["model"]).lower()
        odometer = row["odometer_num"]

        # Invalid prices
        if pd.isna(price) or price <= 0:
            reasons[i].append("invalid_or_missing_price")

        # Suspicious price patterns
        elif is_suspicious_price(price):
            reasons[i].append("suspicious_price_pattern")

        # High prices require review, not automatic removal
        if pd.notna(price) and price > 500000:
            reasons[i].append("high_price_manual_review")

        # Possible dealer information in the model field
        if re.search(
            r"\b(inc|suite|hours|longview|telegraph|"
            r"phone|call|www|http)\b",
            model
        ):
            reasons[i].append("possible_malformed_model")

        # Common placeholder odometer values
        if pd.notna(odometer):
            odo_text = str(int(odometer))

            if (
                len(odo_text) >= 6
                and len(set(odo_text)) == 1
            ) or odo_text in ["1234567", "12345678"]:
                reasons[i].append("suspicious_odometer")

    chunk["review_reason"] = [
        "; ".join(reason) for reason in reasons
    ]

    flagged = chunk[chunk["review_reason"] != ""]

    if not flagged.empty:
        columns = [
            "id", "price", "year", "manufacturer",
            "model", "odometer", "state", "review_reason"
        ]

        review_list.append(flagged[columns])


if review_list:
    result = pd.concat(review_list, ignore_index=True)
else:
    result = pd.DataFrame()

result.to_csv(
    "reports/price_review_candidates.csv",
    index=False
)

print("Price review completed!")
print(f"Flagged listings: {len(result):,}")
print("Report saved: reports/price_review_candidates.csv")
print("Original dataset has not been modified.")