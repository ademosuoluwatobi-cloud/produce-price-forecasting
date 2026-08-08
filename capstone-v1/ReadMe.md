# 🍅 Produce Price Forecasting: 3MTT Capstone Project

Predicting retail market prices for perishable agricultural produce (such as tomatoes, onions, and peppers) across Nigerian market centers using time series machine learning.

## 📌 Project Overview
This project delivers a complete machine learning solution to forecast volatile agricultural produce prices in Nigeria. Grounded in the 3MTT Data Science curriculum, the pipeline covers the entire workflow: from data cleaning and exploratory analysis to lag feature engineering, regression modeling, and performance evaluation.

## 📊 Model Evaluation Results

| Model Architecture | MAE (NGN) | RMSE (NGN) | R² Score |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | 29.78 | 37.44 | 0.9439 |
| **Decision Tree Regressor** | 35.31 | 44.82 | 0.9196 |
| **Random Forest Regressor** | **28.70** | **36.34** | **0.9471** |

* **Winning Model:** Random Forest Regressor ($R^2 = 0.9471$)
* **Mean Absolute Error (MAE):** ₦28.70 per kg
* **Root Mean Squared Error (RMSE):** ₦36.34 per kg
* **Key Price Drivers:** The 1 week prior price (`price_lag_1`), the 4 week rolling mean, and month seasonality.

## 📁 Repository Structure

```text
Capstone Project/
├── data/
│   └── wfp_food_prices_nga_simulated.csv
├── models/
│   ├── produce_price_rf_model.pkl
│   └── produce_price_scaler.pkl
├── notebooks/
│   └── Produce_Price_Forecasting_Capstone.ipynb
├── README.md
└── requirements.txt