import pandas as pd

file_path = "reports/price_review_candidates.csv"

df = pd.read_csv(file_path)

print("\nPRICE REVIEW SUMMARY")
print("--------------------")

# Count each review reason
reason_counts = (
    df["review_reason"]
    .str.split("; ")
    .explode()
    .value_counts()
)

print("\nListings by reason:")
print(reason_counts)

print("\nTotal flagged listings:", len(df))

# Save summary
reason_counts.to_csv("reports/price_review_summary.csv")

print("\nSummary saved to reports/price_review_summary.csv")