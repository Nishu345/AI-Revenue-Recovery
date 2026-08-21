# 💳 AI Revenue Recovery & Payment Failure Analytics

An AI-powered FinTech analytics platform that analyzes payment failures, identifies high-risk transactions and estimates potential revenue recovery opportunities.

## 🚀 Key Features

- Payment transaction analytics
- Success and failure rate analysis
- Revenue-at-risk calculation
- Payment method performance analysis
- Bank-wise failure analysis
- Failure reason analysis
- Hourly failure pattern analysis
- Machine Learning based payment failure prediction
- Transaction risk scoring
- Revenue recovery recommendations
- Interactive Streamlit dashboard

## 🧠 Machine Learning

The project uses a Random Forest classification model to predict the probability of payment failure.

### Features

- Transaction amount
- Payment method
- Bank
- Device type
- Location
- Customer type
- Retry count
- Transaction hour

### Output

The model generates:

- Failure probability
- Risk level
- Recovery probability
- Potential recovery amount
- Recommended recovery action

## 🛠️ Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## 📊 Project Architecture

Transaction Data
↓
Data Processing
↓
Business Analytics
↓
Visualization
↓
ML Failure Prediction
↓
Risk Scoring
↓
Recovery Recommendation
↓
Potential Revenue Recovery

## ▶️ Run Locally

```bash
python -m streamlit run app.py