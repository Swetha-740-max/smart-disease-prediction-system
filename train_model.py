
import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

# Project folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "disease_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load dataset
data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Validate dataset
if "disease" not in data.columns:
    raise ValueError("Disease column is missing.")

if data.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

# Separate symptoms and disease labels
X = data.drop(columns=["disease"])
y = data["disease"]

if not X.isin([0, 1]).all().all():
    raise ValueError("Symptoms must contain only 0 or 1.")

# Create demonstration model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train using all available records
model.fit(X, y)

# Create models folder
os.makedirs(MODEL_DIR, exist_ok=True)

# Save trained model and symptom names
joblib.dump(
    model,
    os.path.join(MODEL_DIR, "disease_model.pkl")
)

joblib.dump(
    list(X.columns),
    os.path.join(MODEL_DIR, "symptoms.pkl")
)

print("Demonstration model trained successfully!")
print("Model files saved in the models folder.")
print("Note: This model is not medically validated.")
