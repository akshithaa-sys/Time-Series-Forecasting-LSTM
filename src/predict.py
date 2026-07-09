"""
predict.py

Load the trained LSTM model and make predictions.
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model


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

print("Loading trained model...")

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
print("X_test Shape :", X_test.shape)


# ---------------------------------------------------------
# Predict
# ---------------------------------------------------------

print("\nPredicting...")

predictions = model.predict(X_test)

print("Prediction Completed!")


# ---------------------------------------------------------
# Convert Back to Original Scale
# ---------------------------------------------------------

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)


# ---------------------------------------------------------
# Plot Actual vs Predicted
# ---------------------------------------------------------

plt.figure(figsize=(12,6))

plt.plot(actual, label="Actual Price")

plt.plot(predictions, label="Predicted Price")

plt.title("Actual vs Predicted Stock Price")

plt.xlabel("Time")

plt.ylabel("Stock Price")

plt.legend()

plt.grid(True)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "actual_vs_predicted.png"
    )
)

plt.show()


# ---------------------------------------------------------
# Future Prediction (Next 30 Days)
# ---------------------------------------------------------

print("\nPredicting Next 30 Days...")

last_sequence = X_test[-1]

future_predictions = []

current = last_sequence.copy()

for _ in range(30):

    pred = model.predict(
        current.reshape(1,60,1),
        verbose=0
    )

    future_predictions.append(pred[0,0])

    current = np.append(
        current[1:],
        pred
    ).reshape(60,1)


future_predictions = np.array(
    future_predictions
).reshape(-1,1)

future_predictions = scaler.inverse_transform(
    future_predictions
)


# ---------------------------------------------------------
# Plot Future Prediction
# ---------------------------------------------------------

plt.figure(figsize=(12,5))

plt.plot(
    future_predictions,
    marker="o"
)

plt.title("Next 30 Days Stock Price Prediction")

plt.xlabel("Days")

plt.ylabel("Predicted Price")

plt.grid(True)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "future_prediction.png"
    )
)

plt.show()


# ---------------------------------------------------------
# Print Future Prices
# ---------------------------------------------------------

print("\nNext 30 Days Predicted Prices:\n")

for i, price in enumerate(future_predictions, start=1):

    print(
        f"Day {i:2d} : {price[0]:.2f}"
    )


print("\n====================================")
print("Prediction Completed Successfully!")
print("====================================")