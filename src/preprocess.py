import os
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler


# -------------------------------------------------
# Get Project Root
# -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "AAPL.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")


# Create models folder if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)


# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset Loaded Successfully!\n")


# -------------------------------------------------
# Display Dataset Information
# -------------------------------------------------

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())


# -------------------------------------------------
# Convert Date Column
# -------------------------------------------------

df["Date"] = pd.to_datetime(df["Date"])


# -------------------------------------------------
# Select Close Price
# -------------------------------------------------

data = df["Close"].values.reshape(-1, 1)


# -------------------------------------------------
# Normalize Data
# -------------------------------------------------

scaler = MinMaxScaler(feature_range=(0, 1))

scaled_data = scaler.fit_transform(data)


# -------------------------------------------------
# Save Scaler
# -------------------------------------------------

scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

joblib.dump(scaler, scaler_path)

print("\nScaler Saved Successfully!")


# -------------------------------------------------
# Create Sequences
# -------------------------------------------------

time_step = 60

X = []
y = []

for i in range(time_step, len(scaled_data)):
    X.append(scaled_data[i-time_step:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

X = X.reshape((X.shape[0], X.shape[1], 1))


# -------------------------------------------------
# Train Test Split
# -------------------------------------------------

split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]


# -------------------------------------------------
# Save Preprocessed Files
# -------------------------------------------------

np.save(os.path.join(BASE_DIR, "dataset", "X_train.npy"), X_train)
np.save(os.path.join(BASE_DIR, "dataset", "X_test.npy"), X_test)

np.save(os.path.join(BASE_DIR, "dataset", "y_train.npy"), y_train)
np.save(os.path.join(BASE_DIR, "dataset", "y_test.npy"), y_test)


# -------------------------------------------------
# Print Results
# -------------------------------------------------

print("\n===================================")
print("Preprocessing Completed Successfully")
print("===================================\n")

print("X_train Shape :", X_train.shape)
print("X_test Shape  :", X_test.shape)

print("y_train Shape :", y_train.shape)
print("y_test Shape  :", y_test.shape)

print("\nFiles Saved Successfully!")

print("\nSaved Files:")

print("✔ scaler.pkl")
print("✔ X_train.npy")
print("✔ X_test.npy")
print("✔ y_train.npy")
print("✔ y_test.npy")