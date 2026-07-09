"""
evaluate.py

Evaluate the trained LSTM model using RMSE, MAE and MAPE.
"""

import os
import joblib
import numpy as np

from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error


# ---------------------------------------------------------
# Project Paths
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# Load Model
# ---------------------------------------------------------

print("Loading Model...")

model = load_model(
    os.path.join(MODEL_DIR, "lstm_model.h5")
)

print("Model Loaded Successfully!")


# ---------------------------------------------------------
# Load Scaler
# ---------------------------------------------------------

scaler = joblib.load(
    os.path.join(MODEL_DIR, "scaler.pkl")
)

print("Scaler Loaded Successfully!")


# ---------------------------------------------------------
# Load Test Data
# ---------------------------------------------------------

X_test = np.load(
    os.path.join(DATASET_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATASET_DIR, "y_test.npy")
)

print("Test Data Loaded Successfully!")


# ---------------------------------------------------------
# Predict
# ---------------------------------------------------------

predictions = model.predict(X_test, verbose=0)


# ---------------------------------------------------------
# Convert Back to Original Scale
# ---------------------------------------------------------

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(
    y_test.reshape(-1,1)
)


# ---------------------------------------------------------
# Calculate Metrics
# ---------------------------------------------------------

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

mae = mean_absolute_error(
    actual,
    predictions
)

# Avoid divide-by-zero
epsilon = 1e-8

mape = np.mean(
    np.abs((actual - predictions) / (actual + epsilon))
) * 100


# ---------------------------------------------------------
# Print Metrics
# ---------------------------------------------------------

print("\n========== MODEL EVALUATION ==========\n")

print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"MAPE : {mape:.2f}%")

print("\n======================================\n")


# ---------------------------------------------------------
# Save Metrics
# ---------------------------------------------------------

metrics_file = os.path.join(
    OUTPUT_DIR,
    "metrics.txt"
)

with open(metrics_file, "w") as file:

    file.write("LSTM Model Evaluation\n")
    file.write("========================\n\n")

    file.write(f"RMSE : {rmse:.4f}\n")
    file.write(f"MAE  : {mae:.4f}\n")
    file.write(f"MAPE : {mape:.2f}%\n")


print("Metrics Saved Successfully!")

print("\nLocation:")

print(metrics_file)