
import pandas as pd
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

INPUT = Path("data/processed/vehicles_cleaned.csv")
REPORT_DIR = Path("reports")

TEXT_REPORT = REPORT_DIR / "data_quality_audit.txt"
MISSING_REPORT = REPORT_DIR / "data_quality_missing_values.csv"
EXPENSIVE_REPORT = REPORT_DIR / "data_quality_expensive_review.csv"

EXPENSIVE_PRICE_LIMIT = 500_000
MIN_VALID_YEAR = 1886
MAX_VALID_YEAR = datetime.now().year + 1

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

if not INPUT.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {INPUT}"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT, low_memory=False)

total_rows = len(df)
total_columns = len(df.columns)

# --------------------------------------------------
# DATA QUALITY CHECKS
# --------------------------------------------------

price = pd.to_numeric(df["price"], errors="coerce")
year = pd.to_numeric(df["year"], errors="coerce")
odometer = pd.to_numeric(df["odometer"], errors="coerce")

missing_prices = int(price.isna().sum())
invalid_prices = int((price.notna() & (price <= 0)).sum())

duplicate_ids = int(df["id"].duplicated().sum())

invalid_years = int(
    (
        year.notna()
        & (
            (year < MIN_VALID_YEAR)
            | (year > MAX_VALID_YEAR)
        )
    ).sum()
)

negative_odometers = int(
    (odometer.notna() & (odometer < 0)).sum()
)

high_mileage = int(
    (odometer.notna() & (odometer > 1_000_000)).sum()
)

expensive_mask = price > EXPENSIVE_PRICE_LIMIT
expensive_count = int(expensive_mask.sum())

# --------------------------------------------------
# MISSING VALUE ANALYSIS
# --------------------------------------------------

missing_values = pd.DataFrame({
    "Column": df.columns,
    "Missing Count": df.isna().sum().values,
    "Missing Percentage": (
        df.isna().mean().values * 100
    ).round(2),
})

missing_values = missing_values.sort_values(
    "Missing Percentage",
    ascending=False,
)

missing_values.to_csv(
    MISSING_REPORT,
    index=False,
)

# --------------------------------------------------
# EXPENSIVE VEHICLE REVIEW
# --------------------------------------------------

review_columns = [
    "id",
    "price",
    "year",
    "manufacturer",
    "model",
    "odometer",
    "state",
]

available_columns = [
    col for col in review_columns
    if col in df.columns
]

expensive_vehicles = df.loc[
    expensive_mask,
    available_columns
].copy()

expensive_vehicles.to_csv(
    EXPENSIVE_REPORT,
    index=False,
)

# --------------------------------------------------
# PRICE STATISTICS
# --------------------------------------------------

price_statistics = price.describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

# --------------------------------------------------
# GENERATE AUDIT REPORT
# --------------------------------------------------

report = []

report.append("PRICEIQ DATA QUALITY AUDIT")
report.append("=" * 55)
report.append(f"Audit date: {datetime.now():%Y-%m-%d %H:%M:%S}")
report.append(f"Dataset: {INPUT}")
report.append("")

report.append("DATASET OVERVIEW")
report.append("-" * 55)
report.append(f"Total records: {total_rows:,}")
report.append(f"Total columns: {total_columns}")
report.append("")

report.append("QUALITY CHECKS")
report.append("-" * 55)
report.append(f"Missing prices: {missing_prices:,}")
report.append(f"Zero or negative prices: {invalid_prices:,}")
report.append(f"Duplicate IDs: {duplicate_ids:,}")
report.append(f"Invalid vehicle years: {invalid_years:,}")
report.append(f"Negative odometer readings: {negative_odometers:,}")
report.append(f"Odometers above 1 million: {high_mileage:,}")
report.append(f"Listings above $500,000: {expensive_count:,}")
report.append("")

report.append("PRICE DISTRIBUTION")
report.append("-" * 55)
report.append(price_statistics.to_string())
report.append("")

report.append("TOP MISSING-VALUE COLUMNS")
report.append("-" * 55)
report.append(
    missing_values.head(15).to_string(index=False)
)
report.append("")

report.append("GENERATED FILES")
report.append("-" * 55)
report.append(str(TEXT_REPORT))
report.append(str(MISSING_REPORT))
report.append(str(EXPENSIVE_REPORT))
report.append("")

# Basic quality status. High prices and missing values
# are reported, not automatically treated as failures.
critical_issues = (
    missing_prices
    + invalid_prices
    + duplicate_ids
    + negative_odometers
)

report.append("AUDIT RESULT")
report.append("-" * 55)

if critical_issues == 0:
    report.append("PASS: No critical price, ID or mileage issues found.")
else:
    report.append(
        f"REVIEW REQUIRED: {critical_issues:,} critical issues found."
    )

report.append(
    "Note: Unusual years, high mileage, expensive vehicles and "
    "missing values require contextual review."
)

TEXT_REPORT.write_text(
    "\n".join(report),
    encoding="utf-8",
)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n".join(report))

print("\nAudit completed successfully.")
