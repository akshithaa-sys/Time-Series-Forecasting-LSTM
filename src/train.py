"""
train.py

Train the LSTM model and save the trained model.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.callbacks import EarlyStopping

from model import build_lstm_model


# ---------------------------------------------------------
# Project Paths
# ---------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------
# Load Data
# ---------------------------------------------------------

print("Loading preprocessed data...")

X_train = np.load(os.path.join(DATASET_DIR, "X_train.npy"))
X_test = np.load(os.path.join(DATASET_DIR, "X_test.npy"))

y_train = np.load(os.path.join(DATASET_DIR, "y_train.npy"))
y_test = np.load(os.path.join(DATASET_DIR, "y_test.npy"))

print("Data Loaded Successfully!\n")

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# ---------------------------------------------------------
# Build Model
# ---------------------------------------------------------

model = build_lstm_model((X_train.shape[1], X_train.shape[2]))

print("\nModel Created Successfully!\n")

model.summary()


# ---------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)


# ---------------------------------------------------------
# Train Model
# ---------------------------------------------------------

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

print("\nTraining Completed!\n")


# ---------------------------------------------------------
# Save Model
# ---------------------------------------------------------

model.save(os.path.join(MODEL_DIR, "lstm_model.h5"))

print("Model Saved Successfully!")


# ---------------------------------------------------------
# Save Training History
# ---------------------------------------------------------

with open(
    os.path.join(MODEL_DIR, "training_history.pkl"),
    "wb"
) as file:

    pickle.dump(history.history, file)

print("Training History Saved!")


# ---------------------------------------------------------
# Plot Loss Curve
# ---------------------------------------------------------

plt.figure(figsize=(10,5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))

plt.show()

print("Loss Curve Saved!")


# ---------------------------------------------------------
# Finish
# ---------------------------------------------------------

print("\n===================================")
print("Model Training Completed Successfully")
print("===================================\n")