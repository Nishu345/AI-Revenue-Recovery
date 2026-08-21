import pandas as pd
import numpy as np

# Reproducibility
np.random.seed(42)

# Number of transactions
N = 50_000

# -----------------------------
# Basic transaction information
# -----------------------------

transaction_id = [
    f"TXN{100000 + i}"
    for i in range(N)
]

timestamps = pd.date_range(
    start="2026-01-01",
    end="2026-06-30",
    periods=N
)

amounts = np.round(
    np.random.lognormal(
        mean=7.2,
        sigma=1.0,
        size=N
    ),
    2
)

# Keep transaction amount within realistic range
amounts = np.clip(amounts, 50, 200000)

payment_methods = np.random.choice(
    ["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet"],
    size=N,
    p=[0.45, 0.22, 0.18, 0.10, 0.05]
)

banks = np.random.choice(
    [
        "HDFC Bank",
        "SBI",
        "ICICI Bank",
        "Axis Bank",
        "Kotak Bank",
        "Other"
    ],
    size=N,
    p=[0.20, 0.22, 0.18, 0.15, 0.10, 0.15]
)

device_types = np.random.choice(
    ["Android", "iOS", "Windows", "Mac"],
    size=N,
    p=[0.55, 0.20, 0.18, 0.07]
)

locations = np.random.choice(
    [
        "Delhi NCR",
        "Mumbai",
        "Bangalore",
        "Hyderabad",
        "Chennai",
        "Pune",
        "Kolkata",
        "Other"
    ],
    size=N
)

customer_types = np.random.choice(
    ["New", "Returning", "VIP"],
    size=N,
    p=[0.35, 0.55, 0.10]
)

retry_count = np.random.choice(
    [0, 1, 2, 3],
    size=N,
    p=[0.70, 0.20, 0.07, 0.03]
)

# -----------------------------
# Create failure probability
# -----------------------------

hour = timestamps.hour

failure_probability = np.full(N, 0.10)

# Payment-method effects
failure_probability += np.where(
    payment_methods == "Net Banking", 0.06, 0
)

failure_probability += np.where(
    payment_methods == "Wallet", 0.03, 0
)

failure_probability += np.where(
    payment_methods == "UPI", 0.02, 0
)

# Bank effects
failure_probability += np.where(
    banks == "Other", 0.04, 0
)

failure_probability += np.where(
    banks == "SBI", 0.02, 0
)

# High-value transaction effect
failure_probability += np.where(
    amounts > 50000, 0.08, 0
)

# Peak-hour effect
failure_probability += np.where(
    (hour >= 19) & (hour <= 22),
    0.06,
    0
)

# New customer effect
failure_probability += np.where(
    customer_types == "New",
    0.04,
    0
)

# Retry effect
failure_probability += retry_count * 0.04

# Cap probability
failure_probability = np.clip(
    failure_probability,
    0.03,
    0.70
)

# -----------------------------
# Generate transaction status
# -----------------------------

random_values = np.random.random(N)

transaction_status = np.where(
    random_values < failure_probability,
    "Failed",
    "Success"
)

# -----------------------------
# Failure reasons
# -----------------------------

failure_reasons = []

for status in transaction_status:

    if status == "Success":
        failure_reasons.append("None")

    else:
        reason = np.random.choice(
            [
                "Insufficient Balance",
                "Bank Declined",
                "Technical Error",
                "Timeout",
                "Authentication Failed",
                "Payment Limit Exceeded"
            ],
            p=[
                0.20,
                0.25,
                0.20,
                0.15,
                0.10,
                0.10
            ]
        )

        failure_reasons.append(reason)

# -----------------------------
# Create DataFrame
# -----------------------------

df = pd.DataFrame({
    "transaction_id": transaction_id,
    "timestamp": timestamps,
    "amount": amounts,
    "payment_method": payment_methods,
    "bank": banks,
    "device_type": device_types,
    "location": locations,
    "customer_type": customer_types,
    "retry_count": retry_count,
    "transaction_status": transaction_status,
    "failure_reason": failure_reasons
})

# -----------------------------
# Save dataset
# -----------------------------

output_path = "data/payment_transactions.csv"

df.to_csv(
    output_path,
    index=False
)

print("=" * 60)
print("PAYMENT DATASET GENERATED SUCCESSFULLY")
print("=" * 60)

print(f"Total transactions : {len(df):,}")
print(f"Total columns      : {len(df.columns)}")
print(f"Successful         : {(df['transaction_status'] == 'Success').sum():,}")
print(f"Failed             : {(df['transaction_status'] == 'Failed').sum():,}")

print("\nDataset saved to:")
print(output_path)

print("\nFirst 5 rows:")
print(df.head())