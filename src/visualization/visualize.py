"""
Visualization module for Air Quality analysis.

This module provides reusable plotting functions for:
- Exploratory Data Analysis (EDA)
- Model results visualization
- Time series analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def apply_plot_settings():
    """Apply consistent matplotlib styling for all plots."""
    import matplotlib as mpl
    from cycler import cycler
    
    colors = cycler(color=plt.get_cmap("tab10").colors)
    
    mpl.style.use("ggplot")
    mpl.rcParams["figure.figsize"] = (12, 6)
    mpl.rcParams["axes.facecolor"] = "white"
    mpl.rcParams["axes.grid"] = True
    mpl.rcParams["grid.color"] = "lightgray"
    mpl.rcParams["axes.prop_cycle"] = colors
    mpl.rcParams["axes.linewidth"] = 1
    mpl.rcParams["xtick.color"] = "black"
    mpl.rcParams["ytick.color"] = "black"
    mpl.rcParams["font.size"] = 11
    mpl.rcParams["figure.titlesize"] = 14
    mpl.rcParams["figure.dpi"] = 100


def plot_aqi_distribution(df, aqi_col='AQI', bins=50, title="AQI Distribution"):
    """
    Plot AQI distribution with histogram and KDE.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    aqi_col : str
        Name of AQI column
    bins : int
        Number of bins for histogram
    title : str
        Plot title
    """
    plt.figure(figsize=(5, 5))
    sns.histplot(df[aqi_col], bins=bins, kde=True, color='skyblue')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("AQI", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_aqi_bucket_distribution(df, bucket_col='AQI_Bucket', 
                                  order=None, title="AQI Category Distribution"):
    """
    Plot distribution of AQI categories.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    bucket_col : str
        Name of AQI bucket column
    order : list
        Order of categories to display
    title : str
        Plot title
    """
    if order is None:
        order = ['Good', 'Moderate', 'Poor', 'Very Poor', 'Severe']
    
    plt.figure(figsize=(10, 5))
    sns.countplot(x=bucket_col, data=df, order=order, palette='Set2')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("AQI Category", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_correlation_matrix(df, numeric_cols=None, title="Correlation Matrix of Numeric Features"):
    """
    Plot correlation heatmap for numeric features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    numeric_cols : list
        Numeric columns to include (if None, auto-select)
    title : str
        Plot title
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    plt.figure(figsize=(12, 10))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True,
                cbar_kws={'label': 'Correlation'})
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_aqi_time_series(df, city_col='City', aqi_col='AQI', date_col='Date',
                         sample_city=None, title=None):
    """
    Plot AQI time series for a specific city.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    city_col : str
        Name of city column
    aqi_col : str
        Name of AQI column
    date_col : str
        Name of date column
    sample_city : str
        City to plot (if None, uses first unique city)
    title : str
        Plot title
    """
    if sample_city is None:
        sample_city = df[city_col].unique()[0]
    
    city_df = df[df[city_col] == sample_city].sort_values(date_col)
    
    if title is None:
        title = f"AQI Trend Over Time in {sample_city}"
    
    plt.figure(figsize=(14, 5))
    sns.lineplot(x=date_col, y=aqi_col, data=city_df, linewidth=2)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("AQI", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_aqi_by_month(df, month_col='month', aqi_col='AQI', 
                      title="Monthly AQI Variation"):
    """
    Plot AQI variation by month (boxplot).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    month_col : str
        Name of month column
    aqi_col : str
        Name of AQI column
    title : str
        Plot title
    """
    plt.figure(figsize=(12, 5))
    sns.boxplot(x=month_col, y=aqi_col, data=df, palette='Set3')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Month", fontsize=12)
    plt.ylabel("AQI", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_aqi_by_city(df, city_col='City', aqi_col='AQI', 
                     top_n=10, title="AQI by City"):
    """
    Plot mean AQI for each city (top N cities).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    city_col : str
        Name of city column
    aqi_col : str
        Name of AQI column
    top_n : int
        Number of top cities to display
    title : str
        Plot title
    """
    city_aqi = df.groupby(city_col)[aqi_col].mean().sort_values(ascending=False).head(top_n)
    
    plt.figure(figsize=(12, 6))
    city_aqi.plot(kind='barh', color='coral')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Mean AQI", fontsize=12)
    plt.ylabel("City", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(importances, feature_names, model_name="Model",
                           title=None, top_n=15):
    """
    Plot feature importance from tree-based model.
    
    Parameters:
    -----------
    importances : array-like
        Feature importance values
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    title : str
        Plot title
    top_n : int
        Number of top features to display
    """
    if title is None:
        title = f"{model_name} - Feature Importance (Top {top_n})"
    
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='viridis')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Importance", fontsize=12)
    plt.ylabel("Feature", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_predicted_vs_actual(y_true, y_pred, model_name="Model",
                            title=None):
    """
    Plot predicted vs actual values for regression.
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model
    title : str
        Plot title
    """
    if title is None:
        title = f"{model_name}: Predicted vs Actual AQI"
    
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, color='dodgerblue', s=20)
    
    # Add diagonal line (perfect prediction)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel("Actual AQI", fontsize=12)
    plt.ylabel("Predicted AQI", fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_residuals(y_true, y_pred, model_name="Model"):
    """
    Plot residuals (prediction errors).
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    model_name : str
        Name of the model
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Residuals vs predicted values
    axes[0].scatter(y_pred, residuals, alpha=0.5, color='blue')
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel("Predicted AQI", fontsize=11)
    axes[0].set_ylabel("Residuals", fontsize=11)
    axes[0].set_title(f"{model_name} - Residuals vs Predicted", fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals distribution
    axes[1].hist(residuals, bins=30, color='green', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel("Residuals", fontsize=11)
    axes[1].set_ylabel("Frequency", fontsize=11)
    axes[1].set_title(f"{model_name} - Residuals Distribution", fontsize=12, fontweight='bold')
    axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(cm, class_labels, model_name="Model",
                         title="Confusion Matrix"):
    """
    Plot confusion matrix for classification model.
    
    Parameters:
    -----------
    cm : array-like
        Confusion matrix
    class_labels : list
        Class labels
    model_name : str
        Name of the model
    title : str
        Plot title
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_labels,
                yticklabels=class_labels, cmap='Blues', cbar_kws={'label': 'Count'})
    plt.xlabel("Predicted", fontsize=12)
    plt.ylabel("Actual", fontsize=12)
    plt.title(f"{model_name} - {title}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_model_comparison(results_df, metric='R2', title="Model Comparison"):
    """
    Plot comparison of multiple models across metrics.
    
    Parameters:
    -----------
    results_df : pd.DataFrame
        Results dataframe with models as index and metrics as columns
    metric : str
        Metric to focus on
    title : str
        Plot title
    """
    plt.figure(figsize=(10, 6))
    results_df[metric].sort_values(ascending=False).plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title(f"{title} - {metric}", fontsize=14, fontweight='bold')
    plt.xlabel("Model", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.show()


def plot_lstm_forecast(y_test_original, y_pred_original, city_name="City", 
                       forecast_days=None, title=None):
    """
    Plot LSTM forecast results with actual vs predicted.
    
    Parameters:
    -----------
    y_test_original : array-like
        Actual test values (in original scale)
    y_pred_original : array-like
        Predicted values (in original scale)
    city_name : str
        Name of the city being forecasted
    forecast_days : int or None
        Number of forecast days
    title : str
        Plot title
    """
    if title is None:
        title = f"LSTM Forecast: Actual vs Predicted AQI in {city_name}"
    
    x_axis = np.arange(len(y_test_original))
    
    plt.figure(figsize=(14, 6))
    plt.plot(x_axis, y_test_original, 'o-', label='Actual AQI', linewidth=2, markersize=4)
    plt.plot(x_axis, y_pred_original, 's--', label='Predicted AQI', linewidth=2, markersize=4)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Time Steps (Days)", fontsize=12)
    plt.ylabel("AQI", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_lstm_multistep_forecast(last_sequence, forecast_steps, seq_generator, 
                                  city_name="City", title=None):
    """
    Plot multi-step LSTM forecast for future days.
    
    Parameters:
    -----------
    last_sequence : array-like
        Last known sequence (normalized)
    forecast_steps : array-like
        Forecasted values (normalized)
    seq_generator : object
        SequenceGenerator object with inverse_transform method
    city_name : str
        Name of the city
    title : str
        Plot title
    """
    if title is None:
        title = f"LSTM Multi-Step Forecast: Next {len(forecast_steps)} Days in {city_name}"
    
    # Inverse transform
    last_seq_original = seq_generator.inverse_transform(last_sequence)
    forecast_original = seq_generator.inverse_transform(forecast_steps)
    
    # Create x-axis
    historical_x = np.arange(-len(last_seq_original), 0)
    forecast_x = np.arange(0, len(forecast_original))
    
    plt.figure(figsize=(14, 6))
    
    # Plot historical
    plt.plot(historical_x, last_seq_original, 'o-', label='Historical AQI', 
             linewidth=2, markersize=4, color='blue')
    
    # Plot forecast
    plt.plot(forecast_x, forecast_original, 's--', label='Forecasted AQI', 
             linewidth=2, markersize=6, color='red')
    
    # Add vertical line at forecast boundary
    plt.axvline(x=-0.5, color='gray', linestyle=':', linewidth=2, alpha=0.7)
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Time Steps (Days)", fontsize=12)
    plt.ylabel("AQI", fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_lstm_training_history(history, title="LSTM Training History"):
    """
    Plot LSTM training and validation loss.
    
    Parameters:
    -----------
    history : keras.callbacks.History
        Training history object
    title : str
        Plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title(f"{title} - Loss", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss (MSE)", fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_title(f"{title} - MAE", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("MAE", fontsize=11)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_forecast_residuals(y_test_original, y_pred_original, city_name="City",
                           title=None):
    """
    Plot LSTM forecast residuals analysis.
    
    Parameters:
    -----------
    y_test_original : array-like
        Actual test values
    y_pred_original : array-like
        Predicted values
    city_name : str
        Name of the city
    title : str
        Plot title prefix
    """
    residuals = y_test_original - y_pred_original
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Residuals over time
    axes[0, 0].plot(residuals, marker='o', linestyle='-', alpha=0.7)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0, 0].set_title(f"LSTM Residuals Over Time - {city_name}", 
                         fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel("Time Steps", fontsize=10)
    axes[0, 0].set_ylabel("Residuals (AQI)", fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Residuals distribution
    axes[0, 1].hist(residuals, bins=30, color='green', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[0, 1].set_title(f"LSTM Residuals Distribution - {city_name}", 
                         fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel("Residuals", fontsize=10)
    axes[0, 1].set_ylabel("Frequency", fontsize=10)
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # 3. Residuals vs predicted (heteroscedasticity check)
    axes[1, 0].scatter(y_pred_original, residuals, alpha=0.5, s=20)
    axes[1, 0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[1, 0].set_title(f"LSTM Residuals vs Predicted - {city_name}", 
                         fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel("Predicted AQI", fontsize=10)
    axes[1, 0].set_ylabel("Residuals", fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Q-Q plot (normality check)
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title(f"Q-Q Plot - {city_name}", fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_all_models_comparison(regression_metrics, lstm_metrics, city_name="City",
                              title="Model Performance Comparison"):
    """
    Compare traditional regression models vs LSTM.
    
    Parameters:
    -----------
    regression_metrics : dict
        Dictionary with regression model metrics
    lstm_metrics : dict
        Dictionary with LSTM metrics
    city_name : str
        Name of city
    title : str
        Plot title
    """
    models = list(regression_metrics.keys()) + ['LSTM']
    rmse_scores = [regression_metrics[m]['RMSE'] for m in regression_metrics.keys()] + \
                  [lstm_metrics['RMSE']]
    mae_scores = [regression_metrics[m]['MAE'] for m in regression_metrics.keys()] + \
                 [lstm_metrics['MAE']]
    r2_scores = [regression_metrics[m]['R2'] for m in regression_metrics.keys()] + \
                [lstm_metrics['R2']]
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # RMSE comparison
    colors = ['skyblue']*len(regression_metrics) + ['coral']
    axes[0].bar(models, rmse_scores, color=colors, edgecolor='black', alpha=0.8)
    axes[0].set_title(f"RMSE Comparison - {city_name}", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("RMSE", fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # MAE comparison
    axes[1].bar(models, mae_scores, color=colors, edgecolor='black', alpha=0.8)
    axes[1].set_title(f"MAE Comparison - {city_name}", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("MAE", fontsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # R² comparison
    axes[2].bar(models, r2_scores, color=colors, edgecolor='black', alpha=0.8)
    axes[2].set_title(f"R² Score Comparison - {city_name}", fontsize=12, fontweight='bold')
    axes[2].set_ylabel("R² Score", fontsize=11)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
