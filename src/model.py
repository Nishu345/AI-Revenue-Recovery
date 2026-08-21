import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load data
df = pd.read_csv("data/payment_transactions_processed.csv")

# Features
features = [
    "amount",
    "payment_method",
    "bank",
    "device_type",
    "location",
    "customer_type",
    "retry_count",
    "hour"
]

X = df[features]

# Target
y = (df["transaction_status"] == "Failed").astype(int)

# Categorical features
categorical_features = [
    "payment_method",
    "bank",
    "device_type",
    "location",
    "customer_type"
]

numeric_features = [
    "amount",
    "retry_count",
    "hour"
]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "num",
            "passthrough",
            numeric_features
        )
    ]
)

# Model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train
pipeline.fit(X_train, y_train)

# Evaluate
predictions = pipeline.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("=" * 60)
print("AI PAYMENT FAILURE MODEL")
print("=" * 60)

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
joblib.dump(
    pipeline,
    "models/payment_failure_model.pkl"
)

print("\nModel saved successfully!")
print("models/payment_failure_model.pkl")