# 🔄 Refactored Pipeline Workflow Guide

## Overview

This document explains how the refactored Air Quality Analysis pipeline works end-to-end, following the modular folder structure.

---

## 📊 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│         AIR QUALITY ANALYSIS PIPELINE WORKFLOW              │
│                   (Refactored Structure)                    │
└─────────────────────────────────────────────────────────────┘

INPUT DATA (Kaggle)
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: DATA ACQUISITION                                  │
│  Module: src/data/make_dataset.py                           │
│  Functions: download_dataset() → list_csv_files()           │
│           → load_city_day_data()                            │
├─────────────────────────────────────────────────────────────┤
│  Output: Raw DataFrame (4,461 × 14 columns)                 │
│  Location: In-memory (can save to data/raw/)                │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 2: DATA CLEANING                                     │
│  Module: src/data/make_dataset.py                           │
│  Function: clean_data()                                     │
├─────────────────────────────────────────────────────────────┤
│  Operations:                                                │
│  • Fill numeric columns with median/mean                    │
│  • Fill categorical columns with mode                       │
│  • Detect outliers (IQR or Z-score method)                  │
│  • Flag, remove, or clip outliers                           │
│  • Verify completeness                                      │
├─────────────────────────────────────────────────────────────┤
│  Output: Cleaned DataFrame (0 missing values, outliers flagged/handled)
│  Location: Can save to data/interim/                        │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 3: FEATURE ENGINEERING                               │
│  Module: src/features/build_features.py                     │
│  Functions: extract_temporal_features()                     │
│           → encode_categorical_features()                   │
│           → add_aqi_bucket_column()                         │
├─────────────────────────────────────────────────────────────┤
│  Operations:                                                │
│  • Extract: year, month, day, weekday, quarter, dayofyear  │
│  • Encode: City with TargetEncoder                          │
│  • Create: AQI buckets (Good→Severe)                        │
├─────────────────────────────────────────────────────────────┤
│  Output: Feature-rich DataFrame (+10 features)              │
│  Location: Can save to data/processed/                      │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4: EXPLORATORY DATA ANALYSIS                         │
│  Module: src/visualization/visualize.py                     │
│  Functions: 15+ plot_*() functions                          │
├─────────────────────────────────────────────────────────────┤
│  Visualizations:                                            │
│  • AQI Distribution (histogram + KDE)                       │
│  • Category Distribution (countplot)                        │
│  • Correlation Heatmap (numeric features)                   │
│  • Time Series (AQI over time)                              │
│  • Monthly Variation (boxplot)                              │
│  • Feature Statistics (descriptive)                         │
├─────────────────────────────────────────────────────────────┤
│  Output: Visual insights + statistics                       │
│  Location: Save to reports/figures/                         │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 5: FEATURE PREPARATION                               │
│  Module: src/features/build_features.py                     │
│  Functions: prepare_features_for_modeling()                 │
│           → get_numeric_feature_columns()                   │
├─────────────────────────────────────────────────────────────┤
│  Operations:                                                │
│  • Select features (X)                                      │
│  • Prepare targets (y_reg, y_clf)                           │
│  • Train/test split (80/20)                                 │
│  • StandardScaler normalization                             │
├─────────────────────────────────────────────────────────────┤
│  Output: Scaled training & test sets                        │
│  Location: In-memory (ready for modeling)                   │
└─────────────────────────────────────────────────────────────┘
        ↓
    ┌───┴─────────────────────────────────┬──────────────────┬──────────────────┐
    ↓                                     ↓                  ↓                  ↓
┌─────────────────────────────┐  ┌────────────────────────┐  ┌──────────────────────┐
│  STAGE 6A: REGRESSION       │  │ STAGE 6B: CLASSIFI...  │  │ STAGE 6C: LSTM TIME- │
│  Module: train_model.py     │  │ Module: predict_...    │  │ SERIES               │
│  Class: RegressionModelT... │  │ Class: Classification..│  │ Module: time_series..│
└─────────────────────────────┘  └────────────────────────┘  └──────────────────────┘
    ↓                                     ↓                         ↓
    │ Train 3 models:                     │ Train classifier:       │ Prepare sequences:
    │ • LinearRegression                  │ • RandomForest          │ • 30-day lookback
    │ • RandomForest                      │                         │ • Create sequences
    │ • LightGBM                          │ Evaluate:               │ • Train LSTM model
    │                                     │ • Accuracy              │
    │ Evaluate & select best:             │ • Precision/Recall      │ Forecast:
    │ • R² Score                          │ • F1-Score              │ • 7-day ahead
    │ • RMSE                              │ • Confusion Matrix      │ • Residuals analysis
    │ • MAE                               │                         │
    │                                     │ Extract importance      │ Evaluate:
    │ Extract feature importance          │                         │ • RMSE, MAE, R²
    │                                     │                         │
    ↓                                     ↓                         ↓
    └───┬─────────────────────────────────┬──────────────────┬──────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 7: RESULTS & MODEL COMPARISON                       │
│  Module: predict_model.py + visualization functions        │
│  Function: compare_regression_vs_classification()           │
├─────────────────────────────────────────────────────────────┤
│  Outputs (now includes LSTM):                              │
│  • Best regression model metrics                            │
│  • Classification accuracy & scores                         │
│  • LSTM forecasting metrics & 7-day forecast              │
│  • Feature importance rankings                              │
│  • Agreement between approaches                             │
│  • ALL THREE MODELS COMPARISON (Regression vs LSTM)        │
│  • Visual comparisons (comprehensive)                       │
├─────────────────────────────────────────────────────────────┤
│  Location: In-memory + save plots to reports/figures/       │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 8: MODEL PERSISTENCE                                 │
│  Module: train_model.py, predict_model.py, & time_series.. │
│  Functions: save_model() for all three model types         │
├─────────────────────────────────────────────────────────────┤
│  Saved Artifacts (now includes LSTM):                       │
│  • best_regression_model.pkl                                │
│  • best_regression_model_scaler.pkl                         │
│  • aqi_classifier_model.pkl                                 │
│  • lstm_forecaster_{city}.h5 (NEW - TensorFlow model)      │
│  • lstm_forecaster_{city}_scaler.pkl (NEW - MinMaxScaler)  │
├─────────────────────────────────────────────────────────────┤
│  Location: models/                                          │
└─────────────────────────────────────────────────────────────┘
        ↓
┌─────────────────────────────────────────────────────────────┐
│  STAGE 9: FINAL SUMMARY                                     │
│  Module: run_pipeline.py                                    │
├─────────────────────────────────────────────────────────────┤
│  Summary includes (enhanced with LSTM):                     │
│  • Data statistics                                          │
│  • Regression Results (RMSE, MAE, R²)                      │
│  • Classification Results (Accuracy, Precision, Recall)    │
│  • LSTM Results (RMSE, MAE, R², 7-day forecast)      │
│  • Model Agreement metrics                                  │
│  • All output files generated                               │
├─────────────────────────────────────────────────────────────┤
│  Location: Console output + models/ + reports/figures/      │
└─────────────────────────────────────────────────────────────┘
        ↓
OUTPUT & DEPLOYMENT
```

---

## 🗂️ Folder Structure with Data Flow

```
Project Root
│
├── src/                          ← SOURCE CODE MODULES
│   ├── data/
│   │   ├── __init__.py
│   │   └── make_dataset.py       ← STAGE 1-2: Data loading & cleaning
│   │       ├── download_dataset()
│   │       ├── load_city_day_data()
│   │       └── clean_data()
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py     ← STAGE 3,5: Feature engineering & prep
│   │       ├── extract_temporal_features()
│   │       ├── encode_categorical_features()
│   │       ├── add_aqi_bucket_column()
│   │       └── prepare_features_for_modeling()
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_model.py        ← STAGE 6A: Regression training
│   │   │   ├── RegressionModelTrainer class
│   │   │   └── train_and_evaluate_regression()
│   │   │
│   │   ├── predict_model.py      ← STAGE 6B: Classification training
│   │   │   ├── ClassificationModelTrainer class
│   │   │   └── train_and_evaluate_classification()
│   │   │
│   │   └── time_series_model.py  ← STAGE 6C: LSTM Forecasting 
│   │       ├── SequenceGenerator class
│   │       ├── LSTMTimeSeriesForecaster class
│   │       ├── prepare_city_timeseries_data()
│   │       └── train_and_evaluate_lstm()
│   │
│   └── visualization/
│       ├── __init__.py
│       ├── plot_settings.py      ← Matplotlib configuration
│       └── visualize.py          ← STAGE 4 & 7: EDA & visualization
│           ├── plot_aqi_distribution()
│           ├── plot_correlation_matrix()
│           ├── plot_aqi_time_series()
│           ├── plot_feature_importance()
│           ├── plot_lstm_forecast() 
│           ├── plot_lstm_multistep_forecast() 
│           ├── plot_lstm_training_history() 
│           ├── plot_forecast_residuals() 
│           ├── plot_all_models_comparison() 
│           └── 11+ more plot functions
│
├── data/                         ← DATA STORAGE
│   ├── raw/                      ← Kaggle dataset (STAGE 1 output)
│   ├── interim/                  ← Cleaned data (STAGE 2 output)
│   ├── processed/                ← Feature-engineered data (STAGE 3 output)
│   └── external/
│
├── models/                       ← MODEL PERSISTENCE (STAGE 8)
│   ├── best_regression_model.pkl
│   ├── best_regression_model_scaler.pkl
│   ├── aqi_classifier_model.pkl
│   ├── lstm_forecaster_delhi.h5 (NEW - LSTM model weights)
│   └── lstm_forecaster_delhi_scaler.pkl (NEW - MinMaxScaler)
│
├── reports/                      ← ANALYSIS RESULTS
│   └── figures/                  ← STAGE 4,7 visualizations
│       ├── aqi_distribution.png
│       ├── correlation_matrix.png
│       ├── feature_importance.png
│       └── confusion_matrix.png
│
│
├── environment.yml               ← CONDA DEPENDENCIES
├── requirements.txt              ← PIP DEPENDENCIES
