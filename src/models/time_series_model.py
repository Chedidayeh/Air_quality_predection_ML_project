"""
Time-Series LSTM Forecasting module for Air Quality predictions.

This module handles:
- Sequence generation from time-series data
- LSTM model architecture and training
- Multi-step forecasting
- Model evaluation and persistence
- Confidence interval estimation
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class SequenceGenerator:
    """Generate sequences for time-series LSTM training."""
    
    def __init__(self, lookback=30):
        """
        Initialize sequence generator.
        
        Parameters:
        -----------
        lookback : int
            Number of previous timesteps to use as input (default: 30 days)
        """
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.scaled_data = None
        self.original_data = None
    
    def create_sequences(self, data, lookback=None):
        """
        Create sequences for LSTM training.
        
        Parameters:
        -----------
        data : array-like
            1D array of AQI values
        lookback : int or None
            Lookback window (uses self.lookback if None)
        
        Returns:
        --------
        tuple
            (X sequences, y targets)
        """
        if lookback is None:
            lookback = self.lookback
        
        X, y = [], []
        
        for i in range(len(data) - lookback):
            X.append(data[i:i + lookback])
            y.append(data[i + lookback])
        
        return np.array(X), np.array(y)
    
    def fit_and_transform(self, data):
        """
        Fit scaler on data and transform.
        
        Parameters:
        -----------
        data : array-like
            1D array to normalize
        
        Returns:
        --------
        np.array
            Normalized data
        """
        self.original_data = data.copy()
        data_reshaped = data.reshape(-1, 1)
        self.scaled_data = self.scaler.fit_transform(data_reshaped).flatten()
        return self.scaled_data
    
    def transform(self, data):
        """
        Transform data using fitted scaler.
        
        Parameters:
        -----------
        data : array-like
            1D array to normalize
        
        Returns:
        --------
        np.array
            Normalized data
        """
        data_reshaped = data.reshape(-1, 1)
        return self.scaler.transform(data_reshaped).flatten()
    
    def inverse_transform(self, data):
        """
        Inverse transform normalized data back to original scale.
        
        Parameters:
        -----------
        data : array-like
            Normalized data
        
        Returns:
        --------
        np.array
            Data in original scale
        """
        data_reshaped = data.reshape(-1, 1)
        return self.scaler.inverse_transform(data_reshaped).flatten()


class LSTMTimeSeriesForecaster:
    """
    LSTM-based time-series forecasting model for AQI prediction.
    """
    
    def __init__(self, lookback=30, lstm_units=128, dropout_rate=0.2, random_state=42):
        """
        Initialize LSTM forecaster.
        
        Parameters:
        -----------
        lookback : int
            Number of previous timesteps to use as input
        lstm_units : int
            Number of LSTM units in first layer
        dropout_rate : float
            Dropout rate for regularization
        random_state : int
            Random seed for reproducibility
        """
        self.lookback = lookback
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.random_state = random_state
        self.model = None
        self.history = None
        self.seq_generator = SequenceGenerator(lookback=lookback)
        self.best_val_loss = float('inf')
        
        # Set seeds for reproducibility
        np.random.seed(random_state)
        tf.random.set_seed(random_state)
    
    def build_model(self, input_shape):
        """
        Build LSTM model architecture.
        
        Parameters:
        -----------
        input_shape : tuple
            Shape of input sequences (lookback, n_features)
        """
        self.model = Sequential([
            LSTM(self.lstm_units, activation='relu', input_shape=input_shape, 
                 return_sequences=True),
            Dropout(self.dropout_rate),
            
            LSTM(self.lstm_units // 2, activation='relu', return_sequences=False),
            Dropout(self.dropout_rate),
            
            Dense(self.lstm_units // 4, activation='relu'),
            Dense(1)  # Output layer for AQI prediction
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        print("✓ LSTM model architecture built:")
        self.model.summary()
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, verbose=1):
        """
        Train LSTM model.
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training sequences (n_samples, lookback, n_features)
        y_train : np.ndarray
            Training targets (n_samples,)
        X_val : np.ndarray
            Validation sequences
        y_val : np.ndarray
            Validation targets
        epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        verbose : int
            Verbosity level (0, 1, or 2)
        """
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )
        
        print(f"\n{'='*60}")
        print("TRAINING LSTM TIME-SERIES MODEL")
        print(f"{'='*60}")
        print(f"Training samples: {X_train.shape[0]}")
        print(f"Validation samples: {X_val.shape[0]}")
        print(f"Input shape (per sample): {X_train.shape[1:]}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}\n")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=verbose
        )
        
        print(f"\n✓ Training completed. Best validation loss: {min(self.history.history['val_loss']):.6f}")
    
    def predict(self, X):
        """
        Make predictions on sequences.
        
        Parameters:
        -----------
        X : np.ndarray
            Input sequences
        
        Returns:
        --------
        np.ndarray
            Predictions (in normalized scale)
        """
        return self.model.predict(X, verbose=0).flatten()
    
    def forecast(self, last_sequence, steps=7):
        """
        Generate multi-step forecast.
        
        Parameters:
        -----------
        last_sequence : np.ndarray
            Last known sequence (lookback length)
        steps : int
            Number of future steps to forecast
        
        Returns:
        --------
        np.ndarray
            Multi-step forecast (in normalized scale)
        """
        forecast = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            # Predict next step
            next_pred = self.model.predict(
                current_sequence.reshape(1, self.lookback, 1),
                verbose=0
            )[0, 0]
            
            forecast.append(next_pred)
            
            # Update sequence: remove first element, add prediction
            current_sequence = np.append(current_sequence[1:], next_pred)
        
        return np.array(forecast)
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set.
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test sequences
        y_test : np.ndarray
            Test targets
        
        Returns:
        --------
        dict
            Evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        # Inverse transform to original scale
        y_test_original = self.seq_generator.inverse_transform(y_test)
        y_pred_original = self.seq_generator.inverse_transform(y_pred)
        
        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, y_pred_original)
        r2 = r2_score(y_test_original, y_pred_original)
        
        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'y_pred_original': y_pred_original,
            'y_test_original': y_test_original
        }
        
        return metrics
    
    def get_mape(self, y_true, y_pred):
        """
        Calculate Mean Absolute Percentage Error.
        
        Parameters:
        -----------
        y_true : np.ndarray
            True values
        y_pred : np.ndarray
            Predicted values
        
        Returns:
        --------
        float
            MAPE score
        """
        # Avoid division by zero
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def save_model(self, output_dir="models", model_name="lstm_forecaster"):
        """
        Save trained model and scaler.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save models
        model_name : str
            Name for saved model files
        
        Returns:
        --------
        tuple
            (model_path, scaler_path)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        model_path = os.path.join(output_dir, f"{model_name}.h5")
        scaler_path = os.path.join(output_dir, f"{model_name}_scaler.pkl")
        
        self.model.save(model_path)
        joblib.dump(self.seq_generator.scaler, scaler_path)
        
        print(f"✓ LSTM model saved: {model_path}")
        print(f"✓ Scaler saved: {scaler_path}")
        
        return model_path, scaler_path
    
    @staticmethod
    def load_model(model_path, scaler_path):
        """
        Load trained model and scaler.
        
        Parameters:
        -----------
        model_path : str
            Path to saved LSTM model
        scaler_path : str
            Path to saved scaler
        
        Returns:
        --------
        tuple
            (model, scaler)
        """
        model = keras.models.load_model(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler


def prepare_city_timeseries_data(df, city, date_col='Date', aqi_col='AQI', lookback=30):
    """
    Prepare time-series data for a specific city.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    city : str
        City name to extract
    date_col : str
        Date column name
    aqi_col : str
        AQI column name
    lookback : int
        Lookback window for sequences
    
    Returns:
    --------
    tuple
        (X_train, y_train, X_test, y_test, seq_generator, split_index)
    """
    # Filter for city and sort by date
    city_data = df[df['City'] == city].sort_values(date_col)[aqi_col].values
    
    print(f"\n{'='*60}")
    print(f"Preparing Time-Series Data for {city}")
    print(f"{'='*60}")
    print(f"Total samples: {len(city_data)}")
    print(f"Lookback window: {lookback} days")
    
    # Initialize sequence generator
    seq_gen = SequenceGenerator(lookback=lookback)
    scaled_data = seq_gen.fit_and_transform(city_data)
    
    # Create sequences
    X, y = seq_gen.create_sequences(scaled_data)
    
    print(f"Sequences created: {X.shape[0]}")
    
    # Train-test split (80-20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Training sequences: {X_train.shape[0]}")
    print(f"Test sequences: {X_test.shape[0]}")
    
    # Reshape for LSTM (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    return X_train, y_train, X_test, y_test, seq_gen, split_idx


def train_and_evaluate_lstm(df, city='Delhi', lookback=30, epochs=100, 
                             batch_size=32, random_state=42):
    """
    Complete pipeline for LSTM training and evaluation.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with city and date
    city : str
        City to forecast for
    lookback : int
        Number of days to look back
    epochs : int
        Number of training epochs
    batch_size : int
        Batch size
    random_state : int
        Random seed
    
    Returns:
    --------
    tuple
        (forecaster, metrics, seq_generator)
    """
    # Prepare data
    X_train, y_train, X_test, y_test, seq_gen, split_idx = prepare_city_timeseries_data(
        df, city, lookback=lookback
    )
    
    # Create validation split from training data
    val_split = int(len(X_train) * 0.2)
    X_train_data = X_train[val_split:]
    y_train_data = y_train[val_split:]
    X_val = X_train[:val_split]
    y_val = y_train[:val_split]
    
    # Build and train model
    forecaster = LSTMTimeSeriesForecaster(
        lookback=lookback,
        lstm_units=128,
        dropout_rate=0.2,
        random_state=random_state
    )
    
    forecaster.build_model(input_shape=(lookback, 1))
    forecaster.train(
        X_train_data, y_train_data,
        X_val, y_val,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Evaluate on test set
    metrics = forecaster.evaluate(X_test, y_test)
    
    print(f"\n{'='*60}")
    print(f"LSTM Model Performance on {city}")
    print(f"{'='*60}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(f"MAE: {metrics['MAE']:.4f}")
    print(f"R² Score: {metrics['R2']:.4f}")
    print(f"{'='*60}\n")
    
    return forecaster, metrics, seq_gen
