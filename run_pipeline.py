"""
Air Quality Analysis & Prediction Pipeline
Runs all 8 stages: Data → Cleaning → Features → EDA → Modeling → Results → Persistence

Usage:
    python run_pipeline.py
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import custom modules
from data.make_dataset import (
    download_dataset,
    list_csv_files,
    load_city_day_data,
    clean_data
)

from features.build_features import (
    extract_temporal_features,
    encode_categorical_features,
    add_aqi_bucket_column,
    get_numeric_feature_columns,
    prepare_features_for_modeling,
    check_feature_quality
)

from visualization.visualize import (
    apply_plot_settings,
    plot_aqi_distribution,
    plot_aqi_bucket_distribution,
    plot_correlation_matrix,
    plot_aqi_time_series,
    plot_aqi_by_month,
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_confusion_matrix,
    plot_model_comparison
)

from models.train_model import train_and_evaluate_regression

from models.predict_model import (
    train_and_evaluate_classification,
    compare_regression_vs_classification
)

from models.time_series_model import (
    train_and_evaluate_lstm,
    prepare_city_timeseries_data
)

from visualization.visualize import (
    plot_lstm_forecast,
    plot_lstm_multistep_forecast,
    plot_lstm_training_history,
    plot_forecast_residuals,
    plot_all_models_comparison
)


def print_stage(stage_num, stage_name):
    """Print formatted stage header."""
    print("\n" + "="*70)
    print(f"STAGE {stage_num}: {stage_name}")
    print("="*70)


def print_success(message):
    """Print success message."""
    print(f"✓ {message}")


def print_info(message):
    """Print info message."""
    print(f"ℹ {message}")


def print_error(message):
    """Print error message."""
    print(f"✗ ERROR: {message}")


def main():
    """Execute the complete pipeline."""
    
    print("\n" + "="*70)
    print("🔄 AIR QUALITY ANALYSIS & PREDICTION PIPELINE")
    print("="*70)
    print("Starting execution with 9 stages (Regression + Classification + LSTM)...\n")
    
    try:
        # =====================================================================
        # STAGE 1: DATA ACQUISITION
        # =====================================================================
        print_stage(1, "DATA ACQUISITION")
        print_info("Downloading dataset from Kaggle...")
        
        try:
            data_dir = download_dataset("rohanrao/air-quality-data-in-india")
            print_success(f"Dataset downloaded to: {data_dir}")
        except Exception as e:
            print_error(f"Failed to download dataset: {str(e)}")
            print_info("Make sure you have Kaggle credentials configured")
            return False
        
        print_info("Listing available CSV files...")
        csv_files = list_csv_files(data_dir)
        print_success(f"Found {len(csv_files)} CSV files: {csv_files}")
        
        print_info("Loading city_day.csv...")
        df_city = load_city_day_data(data_dir, display_info=True)
        print_success(f"Loaded dataset: {df_city.shape[0]} rows × {df_city.shape[1]} columns")
        
        # =====================================================================
        # STAGE 2: DATA CLEANING
        # =====================================================================
        print_stage(2, "DATA CLEANING")
        print_info("Cleaning dataset...")
        
        df = clean_data(
            df_city, 
            numeric_strategy='median', 
            categorical_strategy='mode',
            handle_outliers=False, # set to true to activate outlier handling (not required for our context)
        )
        
        missing_count = df.isna().sum().sum()
        print_success(f"Data cleaned: {df.shape} with {missing_count} missing values")
        
        # Show outlier information if flagging was used
        if '_outlier_flag' in df.columns:
            outlier_count = df['_outlier_flag'].sum()
            outlier_pct = (outlier_count / len(df) * 100)
            print_info(f"Flagged {outlier_count} rows ({outlier_pct:.2f}%) containing outliers")
        
        print_info("Data types after cleaning:")
        print(df.dtypes)
        print_info("First 5 rows of cleaned data:")
        print(df.head())
        # =====================================================================
        # STAGE 3: FEATURE ENGINEERING
        # =====================================================================
        print_stage(3, "FEATURE ENGINEERING")
        
        print_info("Extracting temporal features...")
        df = extract_temporal_features(df, date_col='Date')
        print_success("Temporal features extracted (year, month, day, weekday, etc.)")
        print_info("First 5 rows after temporal feature extraction:")
        print(df.head())
        
        print_info("Adding AQI bucket classification...")
        df = add_aqi_bucket_column(df, aqi_col='AQI', bucket_col='AQI_Bucket')
        aqi_bucket_dist = df['AQI_Bucket'].value_counts().sort_index()
        print_success(f"AQI buckets created:\n{aqi_bucket_dist}")
        
        print_info("Encoding categorical features...")
        df, encoders = encode_categorical_features(
            df,
            categorical_cols=['City'],
            target_col='AQI',
            method='target'
        )
        print_success("Categorical features encoded")
        
        print_info("Identifying numeric features...")
        numeric_cols = get_numeric_feature_columns(df, exclude_cols=['AQI'])
        print_success(f"Total numeric features: {len(numeric_cols)}")
        print_info(f"Features: {numeric_cols}")
        
        # =====================================================================
        # STAGE 4: EXPLORATORY DATA ANALYSIS
        # =====================================================================
        print_stage(4, "EXPLORATORY DATA ANALYSIS")
        
        print_info("Checking feature quality...")
        quality_report = check_feature_quality(df, numeric_cols)
        print(quality_report)
        print_success("Feature quality check complete")
        
        print_info("Applying plot settings...")
        apply_plot_settings()
        print_success("Plot settings applied")
        
        # Create reports/figures directory if it doesn't exist
        os.makedirs("reports/figures", exist_ok=True)
        
        print_info("Generating visualizations...")
        print(df.info())
        
        try:
            plot_aqi_distribution(df, aqi_col='AQI', bins=50)
            print_success("AQI distribution plot saved")
        except Exception as e:
            print_error(f"Failed to create AQI distribution plot: {str(e)}")
        
        try:
            plot_aqi_bucket_distribution(df, bucket_col='AQI_Bucket')
            print_success("AQI bucket distribution plot saved")
        except Exception as e:
            print_error(f"Failed to create bucket distribution plot: {str(e)}")
        
        try:
            plot_correlation_matrix(df, numeric_cols=numeric_cols)
            print_success("Correlation matrix plot saved")
        except Exception as e:
            print_error(f"Failed to create correlation matrix: {str(e)}")
        
        try:
            plot_aqi_time_series(df, city_col='City', aqi_col='AQI', date_col='Date')
            print_success("Time series plot saved")
        except Exception as e:
            print_error(f"Failed to create time series plot: {str(e)}")
        
        try:
            plot_aqi_by_month(df, month_col='month', aqi_col='AQI')
            print_success("Monthly variation plot saved")
        except Exception as e:
            print_error(f"Failed to create monthly variation plot: {str(e)}")
        
        # =====================================================================
        # STAGE 5: FEATURE PREPARATION FOR MODELING
        # =====================================================================
        print_stage(5, "FEATURE PREPARATION FOR MODELING")
        
        print_info("Preparing features and targets...")
        X, y_reg = prepare_features_for_modeling(
            df,
            feature_cols=numeric_cols,
            target_col='AQI'
        )
        print_success(f"Features prepared: {X.shape}")
        
        print_info("Extracting classification target...")
        y_clf = df['AQI_Bucket']
        print_success(f"Classification target shape: {y_clf.shape}")
        
        print_info("Performing train/test split (80/20)...")
        X_train, X_test, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
            X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
        )
        print_success(f"Training set: {X_train.shape}")
        print_success(f"Test set: {X_test.shape}")
        
        print_info("Scaling features with StandardScaler...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        print_success("Features scaled and normalized")
        
        # =====================================================================
        # STAGE 6A: REGRESSION MODEL TRAINING
        # =====================================================================
        print_stage("6A", "REGRESSION MODEL TRAINING")
        
        print_info("Training regression models (Linear, RandomForest, LightGBM)...")
        trainer_reg, results_reg = train_and_evaluate_regression(
            X_train,
            X_test,
            y_train_reg,
            y_test_reg,
            feature_names=X_train.columns.tolist(),
            random_state=42
        )
        
        print("\nRegression Results:")
        print(results_reg.round(4))
        print_success(f"Best model: {trainer_reg.best_model_name}")
        
        print_info("Getting regression predictions...")
        y_pred_reg = trainer_reg.get_predictions(X_test)
        print_success("Predictions generated")
        
        try:
            plot_predicted_vs_actual(
                y_test_reg, y_pred_reg,
                model_name=trainer_reg.best_model_name
            )
            print_success("Predicted vs Actual plot saved")
        except Exception as e:
            print_error(f"Failed to create prediction plot: {str(e)}")
        
        print_info("Extracting feature importance...")
        feature_importance_df = trainer_reg.get_feature_importance(
            X_train.columns.tolist()
        )
        print_success("Top 10 Important Features:")
        print(feature_importance_df.head(10))
        
        try:
            plot_feature_importance(
                feature_importance_df['Importance'].values,
                feature_importance_df['Feature'].values,
                model_name=trainer_reg.best_model_name
            )
            print_success("Feature importance plot saved")
        except Exception as e:
            print_error(f"Failed to create feature importance plot: {str(e)}")
        
        # =====================================================================
        # STAGE 6B: CLASSIFICATION MODEL TRAINING
        # =====================================================================
        print_stage("6B", "CLASSIFICATION MODEL TRAINING")
        
        print_info("Training classification model (RandomForest)...")
        clf_trainer, metrics_clf = train_and_evaluate_classification(
            X_train,
            X_test,
            y_train_clf,
            y_test_clf,
            feature_names=X_train.columns.tolist(),
            random_state=42
        )
        
        print("\nClassification Metrics:")
        for metric, value in metrics_clf.items():
            # Only print scalar metrics, skip arrays
            if isinstance(value, (int, float, np.floating)):
                print(f"  {metric}: {value:.4f}")
        
        print_success("Classification model trained")
        
        print_info("Generating confusion matrix...")
        cm = clf_trainer.get_confusion_matrix()
        class_labels = ['Good', 'Moderate', 'Poor', 'Very Poor', 'Severe']
        
        try:
            plot_confusion_matrix(cm, class_labels, model_name="Random Forest Classifier")
            print_success("Confusion matrix plot saved")
        except Exception as e:
            print_error(f"Failed to create confusion matrix plot: {str(e)}")
        
        # =====================================================================
        # STAGE 6C: LSTM TIME-SERIES FORECASTING
        # =====================================================================
        print_stage("6C", "LSTM TIME-SERIES FORECASTING")
        
        print_info("Preparing time-series data for LSTM...")
        # Use Delhi as example city (can be made configurable)
        sample_city = df['City'].unique()[0]
        print_info(f"Training LSTM forecaster for: {sample_city}")
        
        try:
            lstm_forecaster, lstm_metrics, seq_gen = train_and_evaluate_lstm(
                df,
                city=sample_city,
                lookback=30,
                epochs=50,
                batch_size=16,
                random_state=42
            )
            print_success("LSTM model trained successfully")
            
            print(f"\nLSTM Model Metrics for {sample_city}:")
            print(f"  • RMSE: {lstm_metrics['RMSE']:.4f}")
            print(f"  • MAE: {lstm_metrics['MAE']:.4f}")
            print(f"  • R² Score: {lstm_metrics['R2']:.4f}")
            
            # Get predictions and plot
            y_test_lstm = lstm_metrics['y_test_original']
            y_pred_lstm = lstm_metrics['y_pred_original']
            
            try:
                plot_lstm_forecast(
                    y_test_lstm, y_pred_lstm,
                    city_name=sample_city,
                    title=f"LSTM Forecast: {sample_city} - Actual vs Predicted"
                )
                print_success("LSTM forecast plot saved")
            except Exception as e:
                print_error(f"Failed to create LSTM forecast plot: {str(e)}")
            
            try:
                plot_lstm_training_history(lstm_forecaster.history)
                print_success("Training history plot saved")
            except Exception as e:
                print_error(f"Failed to create training history plot: {str(e)}")
            
            try:
                plot_forecast_residuals(y_test_lstm, y_pred_lstm, city_name=sample_city)
                print_success("Residuals analysis plot saved")
            except Exception as e:
                print_error(f"Failed to create residuals plot: {str(e)}")
            
            # Multi-step forecast (7 days ahead)
            print_info("Generating 7-day ahead forecast...")
            X_train, y_train, X_test, y_test, seq_gen_final, _ = prepare_city_timeseries_data(
                df, sample_city, lookback=30
            )
            last_sequence = X_test[-1].flatten()  # Last known sequence
            forecast_7days = lstm_forecaster.forecast(last_sequence, steps=7)
            
            print_success("7-day forecast generated")
            
            try:
                plot_lstm_multistep_forecast(
                    last_sequence, forecast_7days, seq_gen_final,
                    city_name=sample_city,
                    title=f"7-Day Ahead Forecast: {sample_city}"
                )
                print_success("Multi-step forecast plot saved")
            except Exception as e:
                print_error(f"Failed to create multi-step forecast plot: {str(e)}")
            
            print_success("LSTM forecasting stage completed")
            
        except Exception as e:
            print_error(f"LSTM training failed: {str(e)}")
            import traceback
            traceback.print_exc()
            lstm_forecaster = None
            lstm_metrics = None
        
        # =====================================================================
        # STAGE 7: RESULTS & MODEL COMPARISON
        # =====================================================================
        print_stage(7, "RESULTS & MODEL COMPARISON")
        
        print_info("Comparing regression vs classification approaches...")
        agreement = compare_regression_vs_classification(
            y_test_clf,
            y_pred_reg,
            clf_trainer.predictions
        )
        print_success(f"Agreement between approaches: {agreement:.2%}")
        
        # Compare all models including LSTM
        if lstm_metrics is not None:
            print_info("Creating comprehensive model comparison (Regression + LSTM)...")
            
            # Build regression metrics dict for comparison
            regression_comparison = {}
            for model_name in results_reg.index:
                regression_comparison[model_name] = {
                    'RMSE': results_reg.loc[model_name, 'RMSE'],
                    'MAE': results_reg.loc[model_name, 'MAE'],
                    'R2': results_reg.loc[model_name, 'R2']
                }
            
            try:
                plot_all_models_comparison(
                    regression_comparison,
                    lstm_metrics,
                    city_name=sample_city,
                    title="All Models Comparison: Regression vs LSTM"
                )
                print_success("Comprehensive model comparison plot saved")
            except Exception as e:
                print_error(f"Failed to create comparison plot: {str(e)}")
        
        try:
            plot_model_comparison(
                results_reg, metric='R2',
                title="Regression Model Comparison"
            )
            print_success("Model comparison plot saved")
        except Exception as e:
            print_error(f"Failed to create model comparison plot: {str(e)}")
        
        # =====================================================================
        # STAGE 8: MODEL PERSISTENCE
        # =====================================================================
        print_stage(8, "MODEL PERSISTENCE")
        
        print_info("Saving regression model...")
        try:
            reg_model_path, reg_scaler_path = trainer_reg.save_model(
                output_dir="models",
                model_name="best_regression_model"
            )
            print_success(f"Regression model saved: {reg_model_path}")
            print_success(f"Regression scaler saved: {reg_scaler_path}")
        except Exception as e:
            print_error(f"Failed to save regression model: {str(e)}")
        
        print_info("Saving classification model...")
        try:
            clf_model_path = clf_trainer.save_model(
                output_dir="models",
                model_name="aqi_classifier_model"
            )
            print_success(f"Classification model saved: {clf_model_path}")
        except Exception as e:
            print_error(f"Failed to save classification model: {str(e)}")
        
        print_info("Saving LSTM time-series model...")
        try:
            if lstm_forecaster is not None:
                lstm_model_path, lstm_scaler_path = lstm_forecaster.save_model(
                    output_dir="models",
                    model_name=f"lstm_forecaster_{sample_city.lower()}"
                )
                print_success(f"LSTM model saved: {lstm_model_path}")
                print_success(f"LSTM scaler saved: {lstm_scaler_path}")
            else:
                print_info("LSTM model not available for saving")
        except Exception as e:
            print_error(f"Failed to save LSTM model: {str(e)}")
        
        # =====================================================================
        # FINAL SUMMARY
        # =====================================================================
        print("\n" + "="*70)
        print("📊 PIPELINE EXECUTION SUMMARY")
        print("="*70)
        
        print(f"\n📈 Data Summary:")
        print(f"  • Original shape: {df_city.shape}")
        print(f"  • Cleaned shape: {df.shape}")
        print(f"  • Numeric features: {len(numeric_cols)}")
        print(f"  • Training samples: {X_train.shape[0]}")
        print(f"  • Test samples: {X_test.shape[0]}")
        
        print(f"\n🎯 Regression Results (Best: {trainer_reg.best_model_name}):")
        best_r2 = results_reg.loc[trainer_reg.best_model_name, 'R2']
        best_rmse = results_reg.loc[trainer_reg.best_model_name, 'RMSE']
        best_mae = results_reg.loc[trainer_reg.best_model_name, 'MAE']
        print(f"  • R² Score: {best_r2:.4f}")
        print(f"  • RMSE: {best_rmse:.4f}")
        print(f"  • MAE: {best_mae:.4f}")
        
        print(f"\n🔍 Classification Results:")
        print(f"  • Accuracy: {metrics_clf['accuracy']:.4f}")
        print(f"  • Precision (weighted): {metrics_clf['precision_weighted']:.4f}")
        print(f"  • Recall (weighted): {metrics_clf['recall_weighted']:.4f}")
        print(f"  • F1-Score (weighted): {metrics_clf['f1_weighted']:.4f}")
        
        if lstm_metrics is not None:
            print(f"\n⏳ LSTM Time-Series Results ({sample_city}):")
            print(f"  • RMSE: {lstm_metrics['RMSE']:.4f}")
            print(f"  • MAE: {lstm_metrics['MAE']:.4f}")
            print(f"  • R² Score: {lstm_metrics['R2']:.4f}")
            print(f"  • 7-Day Forecast Generated: ✓")
        
        print(f"\n🔄 Model Agreement:")
        print(f"  • Regression ↔ Classification: {agreement:.2%}")
        
        print(f"\n💾 Output Files Generated:")
        print(f"  • Regression model: models/best_regression_model.pkl")
        print(f"  • Regression scaler: models/best_regression_model_scaler.pkl")
        print(f"  • Classification model: models/aqi_classifier_model.pkl")
        if lstm_metrics is not None:
            print(f"  • LSTM model: models/lstm_forecaster_{sample_city.lower()}.h5")
            print(f"  • LSTM scaler: models/lstm_forecaster_{sample_city.lower()}_scaler.pkl")
        print(f"  • Visualizations: reports/figures/*.png")
        
        print("\n" + "="*70)
        print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70 + "\n")
        
        return True
        
    except Exception as e:
        print("\n" + "="*70)
        print_error(f"Pipeline execution failed: {str(e)}")
        print("="*70 + "\n")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
