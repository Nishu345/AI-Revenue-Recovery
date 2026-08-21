import streamlit as st
import pandas as pd
import plotly.express as px

# ------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------

st.set_page_config(
    page_title="AI Revenue Recovery Dashboard",
    page_icon="💳",
    layout="wide"
)

# ------------------------------------------------
# LOAD DATA
# ------------------------------------------------

DATA_PATH = "data/payment_transactions_processed.csv"

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# ------------------------------------------------
# TITLE
# ------------------------------------------------

st.title("💳 AI Revenue Recovery & Payment Analytics")
st.markdown(
    "Analyze payment failures, revenue leakage and recovery opportunities."
)

st.divider()

# ------------------------------------------------
# KPI CALCULATIONS
# ------------------------------------------------

total_transactions = len(df)

successful = (
    df["transaction_status"] == "Success"
).sum()

failed = (
    df["transaction_status"] == "Failed"
).sum()

success_rate = (
    successful / total_transactions
) * 100

failure_rate = (
    failed / total_transactions
) * 100

total_revenue = df["amount"].sum()

successful_revenue = df.loc[
    df["transaction_status"] == "Success",
    "amount"
].sum()

failed_revenue = df.loc[
    df["transaction_status"] == "Failed",
    "amount"
].sum()

# ------------------------------------------------
# KPI CARDS
# ------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

with col2:
    st.metric(
        "Success Rate",
        f"{success_rate:.2f}%"
    )

with col3:
    st.metric(
        "Successful Revenue",
        f"₹{successful_revenue:,.0f}"
    )

with col4:
    st.metric(
        "Revenue at Risk",
        f"₹{failed_revenue:,.0f}"
    )

st.divider()

# ------------------------------------------------
# TRANSACTION STATUS
# ------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    status_data = (
        df["transaction_status"]
        .value_counts()
        .reset_index()
    )

    status_data.columns = [
        "status",
        "count"
    ]

    fig = px.pie(
        status_data,
        names="status",
        values="count",
        title="Payment Success vs Failure",
        hole=0.45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ------------------------------------------------
# FAILURE REASONS
# ------------------------------------------------

with col2:

    failure_data = (
        df[df["transaction_status"] == "Failed"]
        ["failure_reason"]
        .value_counts()
        .reset_index()
    )

    failure_data.columns = [
        "reason",
        "count"
    ]

    fig = px.bar(
        failure_data,
        x="count",
        y="reason",
        orientation="h",
        title="Payment Failure Reasons"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ------------------------------------------------
# PAYMENT METHOD ANALYSIS
# ------------------------------------------------

st.subheader("💳 Payment Method Performance")

payment_analysis = (
    df.groupby("payment_method")
    .agg(
        transactions=("transaction_id", "count"),
        failed_transactions=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        ),
        revenue=("amount", "sum")
    )
    .reset_index()
)

payment_analysis["failure_rate"] = (
    payment_analysis["failed_transactions"]
    / payment_analysis["transactions"]
) * 100

fig = px.bar(
    payment_analysis,
    x="payment_method",
    y="failure_rate",
    title="Failure Rate by Payment Method",
    text_auto=".2f"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ------------------------------------------------
# BANK ANALYSIS
# ------------------------------------------------

st.subheader("🏦 Bank Performance")

bank_analysis = (
    df.groupby("bank")
    .agg(
        transactions=("transaction_id", "count"),
        failed_transactions=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        ),
        revenue=("amount", "sum")
    )
    .reset_index()
)

bank_analysis["failure_rate"] = (
    bank_analysis["failed_transactions"]
    / bank_analysis["transactions"]
) * 100

fig = px.bar(
    bank_analysis,
    x="bank",
    y="failure_rate",
    title="Failure Rate by Bank",
    text_auto=".2f"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ------------------------------------------------
# HOURLY ANALYSIS
# ------------------------------------------------

st.subheader("⏰ Hourly Payment Failure Trend")

df["hour"] = df["timestamp"].dt.hour

hourly = (
    df.groupby("hour")
    .agg(
        transactions=("transaction_id", "count"),
        failures=(
            "transaction_status",
            lambda x: (x == "Failed").sum()
        )
    )
    .reset_index()
)

hourly["failure_rate"] = (
    hourly["failures"]
    / hourly["transactions"]
) * 100

fig = px.line(
    hourly,
    x="hour",
    y="failure_rate",
    markers=True,
    title="Hourly Payment Failure Rate"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ------------------------------------------------
# REVENUE SUMMARY
# ------------------------------------------------

st.subheader("💰 Revenue Analysis")

revenue_data = pd.DataFrame({
    "Category": [
        "Total Attempted",
        "Successful",
        "Failed / At Risk"
    ],
    "Revenue": [
        total_revenue,
        successful_revenue,
        failed_revenue
    ]
})

fig = px.bar(
    revenue_data,
    x="Category",
    y="Revenue",
    title="Revenue Breakdown",
    text_auto=".2s"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ------------------------------------------------
# DATA TABLE
# ------------------------------------------------

st.subheader("📋 Transaction Data")

st.dataframe(
    df.head(100),
    use_container_width=True
)
# =========================================================
# AI PAYMENT FAILURE PREDICTION
# =========================================================

import joblib

from src.recovery_engine import (
    get_recovery_action,
    calculate_recovery_probability,
    calculate_potential_recovery
)

st.divider()

st.header("🤖 AI Payment Risk Analysis")

try:

    model = joblib.load(
        "models/payment_failure_model.pkl"
    )

    # Prediction dataset
    prediction_df = df.copy()

    model_features = [
        "amount",
        "payment_method",
        "bank",
        "device_type",
        "location",
        "customer_type",
        "retry_count",
        "hour"
    ]

    prediction_df["failure_probability"] = (
        model.predict_proba(
            prediction_df[model_features]
        )[:, 1]
    )

    prediction_df["risk_percentage"] = (
        prediction_df["failure_probability"] * 100
    ).round(2)

    # Risk level
    prediction_df["risk_level"] = pd.cut(
        prediction_df["failure_probability"],
        bins=[-1, 0.30, 0.60, 1],
        labels=["LOW", "MEDIUM", "HIGH"]
    )

    # Recovery probability
    prediction_df["recovery_probability"] = prediction_df.apply(
        lambda row: calculate_recovery_probability(
            row["failure_probability"],
            row["failure_reason"]
        ),
        axis=1
    )

    # Recovery amount
    prediction_df["potential_recovery"] = prediction_df.apply(
        lambda row: calculate_potential_recovery(
            row["amount"],
            row["recovery_probability"]
        ),
        axis=1
    )

    # Only failed transactions
    risk_df = prediction_df[
        prediction_df["transaction_status"] == "Failed"
    ].copy()

    high_risk = risk_df[
        risk_df["risk_level"] == "HIGH"
    ]

    # KPIs
    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "High Risk Transactions",
            f"{len(high_risk):,}"
        )

    with c2:
        st.metric(
            "Potential Recovery",
            f"₹{risk_df['potential_recovery'].sum():,.0f}"
        )

    with c3:
        st.metric(
            "Average Failure Risk",
            f"{risk_df['failure_probability'].mean() * 100:.2f}%"
        )

    st.subheader("🚨 High Risk Failed Transactions")

    display_df = high_risk[
        [
            "transaction_id",
            "amount",
            "payment_method",
            "bank",
            "failure_reason",
            "risk_percentage",
            "risk_level",
            "potential_recovery"
        ]
    ].sort_values(
        "risk_percentage",
        ascending=False
    )

    st.dataframe(
        display_df.head(50),
        width="stretch"
    )

    # Recovery recommendations
    st.subheader("💰 Revenue Recovery Opportunities")

    recovery_df = risk_df.copy()

    recovery_df["recommended_action"] = recovery_df.apply(
        lambda row: get_recovery_action(
            row["failure_reason"],
            row["payment_method"]
        ),
        axis=1
    )

    recovery_display = recovery_df[
        [
            "transaction_id",
            "amount",
            "failure_reason",
            "risk_percentage",
            "recommended_action",
            "potential_recovery"
        ]
    ].sort_values(
        "potential_recovery",
        ascending=False
    )

    st.dataframe(
        recovery_display.head(50),
        width="stretch"
    )

except Exception as e:

    st.error(
        f"AI model could not be loaded: {e}"
    )