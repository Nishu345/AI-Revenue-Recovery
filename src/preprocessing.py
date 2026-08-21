import pandas as pd
import numpy as np


# -----------------------------------------
# 1. Load Dataset
# -----------------------------------------

DATA_PATH = "data/payment_transactions.csv"

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print("Rows:", df.shape[0])
print("Columns:", df.shape[1])


# -----------------------------------------
# 2. Convert Timestamp
# -----------------------------------------

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Extract useful time features
df["date"] = df["timestamp"].dt.date
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.day_name()
df["month"] = df["timestamp"].dt.month_name()


# -----------------------------------------
# 3. Missing Values
# -----------------------------------------

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(df.isnull().sum())


# -----------------------------------------
# 4. Duplicate Transactions
# -----------------------------------------

duplicates = df.duplicated().sum()

print("\n" + "=" * 60)
print("DUPLICATES")
print("=" * 60)

print("Duplicate rows:", duplicates)


# -----------------------------------------
# 5. Transaction Statistics
# -----------------------------------------

total_transactions = len(df)

successful_transactions = (
    df["transaction_status"] == "Success"
).sum()

failed_transactions = (
    df["transaction_status"] == "Failed"
).sum()

success_rate = (
    successful_transactions / total_transactions
) * 100

failure_rate = (
    failed_transactions / total_transactions
) * 100


# -----------------------------------------
# 6. Revenue Analysis
# -----------------------------------------

total_attempted_value = df["amount"].sum()

successful_revenue = df.loc[
    df["transaction_status"] == "Success",
    "amount"
].sum()

failed_revenue = df.loc[
    df["transaction_status"] == "Failed",
    "amount"
].sum()


# -----------------------------------------
# 7. Print KPIs
# -----------------------------------------

print("\n" + "=" * 60)
print("KEY BUSINESS METRICS")
print("=" * 60)

print(f"Total Transactions       : {total_transactions:,}")
print(f"Successful Transactions  : {successful_transactions:,}")
print(f"Failed Transactions      : {failed_transactions:,}")

print(f"\nSuccess Rate             : {success_rate:.2f}%")
print(f"Failure Rate             : {failure_rate:.2f}%")

print(
    f"\nTotal Attempted Revenue  : ₹{total_attempted_value:,.2f}"
)

print(
    f"Successful Revenue       : ₹{successful_revenue:,.2f}"
)

print(
    f"Failed Revenue           : ₹{failed_revenue:,.2f}"
)


# -----------------------------------------
# 8. Failure Reasons
# -----------------------------------------

print("\n" + "=" * 60)
print("TOP FAILURE REASONS")
print("=" * 60)

failure_reason_analysis = (
    df[df["transaction_status"] == "Failed"]
    ["failure_reason"]
    .value_counts()
)

print(failure_reason_analysis)


# -----------------------------------------
# 9. Payment Method Analysis
# -----------------------------------------

print("\n" + "=" * 60)
print("PAYMENT METHOD ANALYSIS")
print("=" * 60)

payment_analysis = (
    df.groupby("payment_method")
    .agg(
        transactions=("transaction_id", "count"),
        failed_transactions=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        ),
        total_amount=("amount", "sum")
    )
)

payment_analysis["failure_rate"] = (
    payment_analysis["failed_transactions"]
    / payment_analysis["transactions"]
) * 100

print(
    payment_analysis.sort_values(
        "failure_rate",
        ascending=False
    )
)


# -----------------------------------------
# 10. Bank Analysis
# -----------------------------------------

print("\n" + "=" * 60)
print("BANK ANALYSIS")
print("=" * 60)

bank_analysis = (
    df.groupby("bank")
    .agg(
        transactions=("transaction_id", "count"),
        failed_transactions=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        ),
        total_amount=("amount", "sum")
    )
)

bank_analysis["failure_rate"] = (
    bank_analysis["failed_transactions"]
    / bank_analysis["transactions"]
) * 100

print(
    bank_analysis.sort_values(
        "failure_rate",
        ascending=False
    )
)


# -----------------------------------------
# 11. Hour-wise Analysis
# -----------------------------------------

print("\n" + "=" * 60)
print("HOURLY FAILURE ANALYSIS")
print("=" * 60)

hour_analysis = (
    df.groupby("hour")
    .agg(
        transactions=("transaction_id", "count"),
        failed_transactions=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        )
    )
)

hour_analysis["failure_rate"] = (
    hour_analysis["failed_transactions"]
    / hour_analysis["transactions"]
) * 100

print(hour_analysis)


# -----------------------------------------
# 12. Save Processed Dataset
# -----------------------------------------

df.to_csv(
    "data/payment_transactions_processed.csv",
    index=False
)

print("\n" + "=" * 60)
print("PROCESSING COMPLETED")
print("=" * 60)

print(
    "Processed dataset saved at:"
    "\ndata/payment_transactions_processed.csv"
)