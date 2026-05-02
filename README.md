# 🌤️ Weather Forecasting & Anomaly Detection

## 📌 Overview

This project focuses on analyzing weather data, detecting anomalies, and forecasting future temperatures using machine learning and time series models. It demonstrates a complete ML pipeline—from data cleaning and exploratory analysis to model building, evaluation, and deployment-ready prediction.

---

## 🚀 Features

* 📊 Exploratory Data Analysis (EDA)
* ⚠️ Anomaly Detection in temperature trends
* 🤖 Machine Learning Model (XGBoost)
* 📈 Time Series Forecasting (Prophet)
* 🔀 Ensemble Model (XGBoost + Prophet)
* 🌍 Location-Based Prediction (city-wise forecasting)
* 🖥️ Interactive Prediction App (Streamlit-ready)

---

## 📂 Project Structure

```
project/
│
├── data/
│   ├── cleaned_weather.csv
│   ├── xgb_predictions.csv
│   ├── prophet_predictions.csv
│
├── notebooks/
│   ├── eda_xgboost.ipynb
│   ├── prophet_model.ipynb
│   ├── ensemble.ipynb
│
├── app/
│   ├── app.py
│   ├── predict.py
│
├── models/
│   └── prophet_model.pkl
│
├── README.md
└── requirements.txt
```

---

## 📊 Exploratory Data Analysis

* Checked missing values (none found)
* Identified seasonal temperature patterns
* Visualized trends over time
* Applied smoothing (rolling average)
* Detected anomalies in temperature

---

## ⚠️ Anomaly Detection

* Used statistical techniques to identify outliers
* Observed abnormal spikes in temperature data
* Cleaned anomalies using smoothing techniques

---

## 🤖 Models Used

### 🔹 XGBoost

* Supervised ML model
* Captures short-term variations
* Achieved:

  * **MAE ≈ 0.48**
  * **RMSE ≈ 0.57**

---

### 🔹 Prophet

* Time series forecasting model
* Captures trend + seasonality
* Achieved:

  * **MAE ≈ 0.83**
  * **RMSE ≈ 0.99**

---

### 🔹 Ensemble Model

* Combined XGBoost and Prophet predictions
* Used weighted averaging
* Result:

  * Best weight = **1.0 (XGBoost only)**
  * Indicates XGBoost performed best independently

---

## 📈 Model Comparison

| Model    | MAE   | RMSE  | Behavior           |
| -------- | ----- | ----- | ------------------ |
| XGBoost  | 0.48  | 0.57  | Accurate, reactive |
| Prophet  | 0.83  | 0.99  | Smooth, seasonal   |
| Ensemble | ~0.47 | ~0.57 | Same as XGBoost    |

---

## 🌍 Location-Based Prediction

* Initial model predicted global trends
* Improved by filtering dataset per location
* Now supports:

  * City-specific forecasting
  * More realistic predictions

---

## 🧠 Key Insights

* XGBoost performs better for short-term prediction
* Prophet captures long-term seasonal patterns
* Ensemble models do not always outperform the best individual model
* Location-specific modeling significantly improves prediction accuracy

---

## 🖥️ Prediction Example

```
Prediction for Bhubaneswar on 2 May 2026: ~20°C (model-based trend)
```

> Note: Predictions are data-driven trends and may differ from real-world weather forecasts.

---

## ⚙️ Tech Stack

* Python
* Pandas, NumPy
* Matplotlib
* XGBoost
* Prophet
* Streamlit (for UI)

---

## ▶️ How to Run

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Run notebooks

* Perform EDA
* Train models
* Generate predictions

### 3. Run app

```
streamlit run app/app.py
```

---

## 🚀 Future Improvements

* Real-time weather API integration
* Multi-location model (global forecasting)
* Hyperparameter tuning
* Deployment (Streamlit Cloud / AWS)

---
