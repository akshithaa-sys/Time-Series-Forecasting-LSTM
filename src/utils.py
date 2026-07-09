"""
utils.py

Utility functions used throughout the project.
"""

import os
import joblib
import pickle
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# Create Folder
# ---------------------------------------------------------

def create_directory(path):
    """
    Create a directory if it doesn't exist.
    """
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------
# Save Scaler
# ---------------------------------------------------------

def save_scaler(scaler, filepath):
    """
    Save MinMaxScaler object.
    """
    joblib.dump(scaler, filepath)
    print(f"Scaler saved at: {filepath}")


# ---------------------------------------------------------
# Load Scaler
# ---------------------------------------------------------

def load_scaler(filepath):
    """
    Load MinMaxScaler object.
    """
    return joblib.load(filepath)


# ---------------------------------------------------------
# Save Training History
# ---------------------------------------------------------

def save_history(history, filepath):
    """
    Save training history using pickle.
    """
    with open(filepath, "wb") as file:
        pickle.dump(history.history, file)

    print(f"Training history saved at: {filepath}")


# ---------------------------------------------------------
# Load Training History
# ---------------------------------------------------------

def load_history(filepath):
    """
    Load training history.
    """
    with open(filepath, "rb") as file:
        return pickle.load(file)


# ---------------------------------------------------------
# Plot Loss Curve
# ---------------------------------------------------------

def plot_loss(history, save_path=None):
    """
    Plot training and validation loss.
    """

    plt.figure(figsize=(10,5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


# ---------------------------------------------------------
# Plot Actual vs Predicted
# ---------------------------------------------------------

def plot_predictions(actual, predicted, save_path=None):
    """
    Plot actual and predicted values.
    """

    plt.figure(figsize=(12,6))

    plt.plot(actual, label="Actual")

    plt.plot(predicted, label="Predicted")

    plt.title("Actual vs Predicted")

    plt.xlabel("Time")

    plt.ylabel("Value")

    plt.legend()

    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


# ---------------------------------------------------------
# Plot Future Prediction
# ---------------------------------------------------------

def plot_future_predictions(predictions, save_path=None):
    """
    Plot future forecast.
    """

    plt.figure(figsize=(10,5))

    plt.plot(predictions, marker="o")

    plt.title("Future Prediction")

    plt.xlabel("Days")

    plt.ylabel("Predicted Value")

    plt.grid(True)

    if save_path:
        plt.savefig(save_path)

    plt.show()


# ---------------------------------------------------------
# Save Metrics
# ---------------------------------------------------------

def save_metrics(rmse, mae, mape, filepath):
    """
    Save evaluation metrics.
    """

    with open(filepath, "w") as file:

        file.write("LSTM Model Evaluation\n")
        file.write("========================\n\n")

        file.write(f"RMSE : {rmse:.4f}\n")
        file.write(f"MAE  : {mae:.4f}\n")
        file.write(f"MAPE : {mape:.2f}%\n")

    print(f"Metrics saved at: {filepath}")


# ---------------------------------------------------------
# Display Dataset Shape
# ---------------------------------------------------------

def print_dataset_shapes(X_train, X_test, y_train, y_test):
    """
    Print dataset shapes.
    """

    print("\nDataset Information")
    print("----------------------")

    print("X_train :", X_train.shape)
    print("X_test  :", X_test.shape)

    print("y_train :", y_train.shape)
    print("y_test  :", y_test.shape)