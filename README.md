# 📈 Time Series Forecasting Using LSTM

## 📌 Project Overview

Time Series Forecasting Using LSTM is a deep learning project that predicts future stock prices using historical stock market data. The project uses Long Short-Term Memory (LSTM), a type of Recurrent Neural Network (RNN), to learn patterns from time-series data and forecast future values.

The application also includes a Flask-based web interface where users can view the predicted stock price along with graphical visualizations of the model's performance.

---

## 🚀 Features

- Historical stock price forecasting using LSTM
- Data preprocessing and normalization
- Model training with TensorFlow/Keras
- Future stock price prediction
- Model evaluation using performance metrics
- Visualization of:
  - Training Loss Curve
  - Actual vs Predicted Prices
  - Future Predictions
- Flask web application for prediction results
- Clean and modular project structure

---

## 🛠 Technologies Used

- Python 3.10
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Flask
- Joblib

---

## 📂 Project Structure

```
Time-Series-Forecasting-LSTM/
│
├── app/
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── dataset/
│   ├── AAPL.csv
│   ├── X_train.npy
│   ├── X_test.npy
│   ├── y_train.npy
│   └── y_test.npy
│
├── models/
│   ├── lstm_model.h5
│   ├── scaler.pkl
│   └── training_history.pkl
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── Data_Preprocessing.ipynb
│   └── ModelTraining.ipynb
│
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── future_prediction.png
│   ├── loss_curve.png
│   └── metrics.txt
│
├── src/
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── utils.py
│   ├── config.py
│   └── __init__.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## ⚙ Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/Time-Series-Forecasting-LSTM.git
```

### 2. Move into the project folder

```bash
cd Time-Series-Forecasting-LSTM
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Step 1: Preprocess the Dataset

```bash
python src/preprocess.py
```

### Step 2: Train the LSTM Model

```bash
python src/train.py
```

### Step 3: Generate Predictions

```bash
python src/predict.py
```

### Step 4: Evaluate the Model

```bash
python src/evaluate.py
```

### Step 5: Run the Flask Application

```bash
cd app
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 📊 Output

The project generates:

- Predicted Stock Price
- Training Loss Curve
- Actual vs Predicted Graph
- Future Stock Price Prediction Graph
- Performance Metrics

---

## 📈 Model

The model uses:

- LSTM Layers
- Dropout Layers
- Dense Output Layer
- Adam Optimizer
- Mean Squared Error (MSE) Loss Function

---

## 📋 Evaluation Metrics

The model performance is evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

---

## 🔮 Future Improvements

- Multi-stock prediction
- Cryptocurrency forecasting
- Weather forecasting support
- Real-time stock data integration
- Interactive Plotly graphs
- Model deployment on cloud platforms

---

