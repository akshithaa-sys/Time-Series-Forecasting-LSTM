"""
config.py

Central configuration file for the
Time Series Forecasting using LSTM project.
"""

import os


# =========================================================
# Project Directories
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


# =========================================================
# Dataset
# =========================================================

DATASET_FILE = os.path.join(DATASET_DIR, "AAPL.csv")


# =========================================================
# Saved Files
# =========================================================

X_TRAIN_FILE = os.path.join(DATASET_DIR, "X_train.npy")
X_TEST_FILE = os.path.join(DATASET_DIR, "X_test.npy")

Y_TRAIN_FILE = os.path.join(DATASET_DIR, "y_train.npy")
Y_TEST_FILE = os.path.join(DATASET_DIR, "y_test.npy")


# =========================================================
# Model Files
# =========================================================

MODEL_FILE = os.path.join(MODEL_DIR, "lstm_model.h5")

# If using the new Keras format, use:
# MODEL_FILE = os.path.join(MODEL_DIR, "lstm_model.keras")

SCALER_FILE = os.path.join(MODEL_DIR, "scaler.pkl")

HISTORY_FILE = os.path.join(MODEL_DIR, "training_history.pkl")


# =========================================================
# Output Files
# =========================================================

LOSS_CURVE = os.path.join(
    OUTPUT_DIR,
    "loss_curve.png"
)

ACTUAL_PREDICTION = os.path.join(
    OUTPUT_DIR,
    "actual_vs_predicted.png"
)

FUTURE_PREDICTION = os.path.join(
    OUTPUT_DIR,
    "future_prediction.png"
)

METRICS_FILE = os.path.join(
    OUTPUT_DIR,
    "metrics.txt"
)


# =========================================================
# Model Hyperparameters
# =========================================================

TIME_STEP = 60

TRAIN_SPLIT = 0.80

LSTM_UNITS = 64

DROPOUT = 0.20

BATCH_SIZE = 32

EPOCHS = 20

LEARNING_RATE = 0.001


# =========================================================
# Random Seed
# =========================================================

RANDOM_STATE = 42


# =========================================================
# Create Required Directories
# =========================================================

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# Test Configuration
# =========================================================

if __name__ == "__main__":

    print("=" * 50)
    print("LSTM PROJECT CONFIGURATION")
    print("=" * 50)

    print("\nProject Directory:")
    print(BASE_DIR)

    print("\nDataset File:")
    print(DATASET_FILE)

    print("\nModel File:")
    print(MODEL_FILE)

    print("\nScaler File:")
    print(SCALER_FILE)

    print("\nTraining Parameters")
    print("----------------------")

    print("Time Step   :", TIME_STEP)
    print("Epochs      :", EPOCHS)
    print("Batch Size  :", BATCH_SIZE)
    print("LSTM Units  :", LSTM_UNITS)
    print("Dropout     :", DROPOUT)

    print("\nConfiguration Loaded Successfully!")