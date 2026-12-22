
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("dataset/fake_job_postings.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Select text columns
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

text_columns = [col for col in text_columns if col in data.columns]

# Combine text information
data["job_text"] = (
    data[text_columns]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
)

# Prepare inputs and labels
X = data["job_text"]
y = data["fraudulent"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build detection model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# Train
print("Training model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions) * 100)

print(classification_report(y_test, predictions))

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/job_model.pkl")

print("Model saved successfully!")


