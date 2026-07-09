import os
import sys
import joblib
import numpy as np

from flask import Flask, render_template

from tensorflow.keras.models import load_model


# ----------------------------------------------------
# Project Paths
# ----------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = Flask(__name__)


# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.h5")

SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

model = load_model(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)


# ----------------------------------------------------
# Home Page
# ----------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# ----------------------------------------------------
# Prediction Page
# ----------------------------------------------------

@app.route("/predict")
def predict():

    X_test = np.load(
        os.path.join(DATASET_DIR, "X_test.npy")
    )

    y_test = np.load(
        os.path.join(DATASET_DIR, "y_test.npy")
    )

    predictions = model.predict(X_test, verbose=0)

    predictions = scaler.inverse_transform(predictions)

    actual = scaler.inverse_transform(
        y_test.reshape(-1,1)
    )

    latest_price = round(predictions[-1][0],2)

    return render_template(

        "result.html",

        latest_prediction=latest_price,

        actual_graph="../outputs/actual_vs_predicted.png",

        future_graph="../outputs/future_prediction.png",

        loss_graph="../outputs/loss_curve.png"

    )


# ----------------------------------------------------
# Run App
# ----------------------------------------------------

if __name__ == "__main__":

    app.run(
        debug=True
    )