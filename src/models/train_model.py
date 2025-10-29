"""
Model training module for regression tasks.

This module handles:
- Training regression models
- Model evaluation and comparison
- Feature importance extraction
- Model persistence (save/load)
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from lightgbm import LGBMRegressor


class RegressionModelTrainer:
    """
    Trainer for regression models with evaluation and persistence utilities.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the trainer.
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = StandardScaler()
    
    def initialize_models(self):
        """Initialize regression models."""
        self.models = {
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(
                n_estimators=200, 
                random_state=self.random_state,
                n_jobs=-1
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=200,
                learning_rate=0.1,
                random_state=self.random_state,
                verbose=-1
            )
        }
        print("✓ Models initialized: LinearRegression, RandomForest, LightGBM")
    
    def scale_data(self, X_train, X_test):
        """
        Scale features using StandardScaler.
        
        Parameters:
        -----------
        X_train : pd.DataFrame or np.ndarray
            Training features
        X_test : pd.DataFrame or np.ndarray
            Test features
        
        Returns:
        --------
        np.ndarray, np.ndarray
            Scaled training and test features
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✓ Data scaled. Training shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled
    
    def train_models(self, X_train_scaled, y_train):
        """
        Train all initialized models.
        
        Parameters:
        -----------
        X_train_scaled : np.ndarray
            Scaled training features
        y_train : pd.Series or np.ndarray
            Training target
        """
        print("\n" + "="*60)
        print("TRAINING REGRESSION MODELS")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...", end=" ")
            model.fit(X_train_scaled, y_train)
            print("✓ Done")
        
        print("\n✓ All models trained successfully")
    
    def evaluate_models(self, X_test_scaled, y_test):
        """
        Evaluate all trained models on test set.
        
        Parameters:
        -----------
        X_test_scaled : np.ndarray
            Scaled test features
        y_test : pd.Series or np.ndarray
            Test target
        
        Returns:
        --------
        pd.DataFrame
            Evaluation results for all models
        """
        print("\n" + "="*60)
        print("EVALUATING REGRESSION MODELS")
        print("="*60)
        
        self.results = {}
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test_scaled)
            
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            
            self.results[name] = {
                "R2": r2,
                "RMSE": rmse,
                "MAE": mae,
                "y_pred": y_pred
            }
            
            print(f"\n{name}:")
            print(f"  R² Score:  {r2:.4f}")
            print(f"  RMSE:      {rmse:.4f}")
            print(f"  MAE:       {mae:.4f}")
        
        results_df = pd.DataFrame({
            name: {k: v for k, v in metrics.items() if k != "y_pred"}
            for name, metrics in self.results.items()
        }).T
        
        # Identify best model
        self.best_model_name = results_df['R2'].idxmax()
        self.best_model = self.models[self.best_model_name]
        
        print(f"\n{'='*60}")
        print(f"✓ Best Model: {self.best_model_name} (R² = {results_df.loc[self.best_model_name, 'R2']:.4f})")
        print(f"{'='*60}")
        
        return results_df
    
    def get_feature_importance(self, feature_names):
        """
        Extract feature importance from tree-based models.
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
        
        Returns:
        --------
        pd.DataFrame or None
            Feature importance dataframe (None if best model is LinearRegression)
        """
        if self.best_model is None:
            print("⚠ No model trained yet. Call train_models() first.")
            return None
        
        if self.best_model_name in ["RandomForest", "LightGBM"]:
            importances = self.best_model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            
            print(f"\n✓ Top 10 Important Features ({self.best_model_name}):")
            print(feature_importance_df.head(10).to_string(index=False))
            
            return feature_importance_df
        else:
            print(f"⚠ {self.best_model_name} does not have feature importance.")
            return None
    
    def get_predictions(self, X_test_scaled, model_name=None):
        """
        Get predictions from a specific model.
        
        Parameters:
        -----------
        X_test_scaled : np.ndarray
            Scaled test features
        model_name : str
            Model name (if None, uses best model)
        
        Returns:
        --------
        np.ndarray
            Predictions
        """
        if model_name is None:
            model_name = self.best_model_name
        
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not found")
        
        return model.predict(X_test_scaled)
    
    def save_model(self, output_dir="models", model_name=None):
        """
        Save best model and scaler to disk.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save models
        model_name : str
            Custom model filename (if None, auto-generated)
        
        Returns:
        --------
        tuple
            Paths to saved model and scaler
        """
        if self.best_model is None:
            print("⚠ No model trained yet.")
            return None, None
        
        os.makedirs(output_dir, exist_ok=True)
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"best_model_{self.best_model_name}_{timestamp}"
        
        model_path = os.path.join(output_dir, f"{model_name}.pkl")
        scaler_path = os.path.join(output_dir, f"{model_name}_scaler.pkl")
        
        joblib.dump(self.best_model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        print(f"✓ Model saved: {model_path}")
        print(f"✓ Scaler saved: {scaler_path}")
        
        return model_path, scaler_path
    
    def load_model(self, model_path, scaler_path=None):
        """
        Load a trained model from disk.
        
        Parameters:
        -----------
        model_path : str
            Path to saved model
        scaler_path : str
            Path to saved scaler (optional)
        
        Returns:
        --------
        Model object, Scaler object
        """
        self.best_model = joblib.load(model_path)
        if scaler_path:
            self.scaler = joblib.load(scaler_path)
        
        print(f"✓ Model loaded: {model_path}")
        if scaler_path:
            print(f"✓ Scaler loaded: {scaler_path}")
        
        return self.best_model, self.scaler


def train_and_evaluate_regression(X_train, X_test, y_train, y_test, 
                                 feature_names=None, random_state=42):
    """
    Convenience function to train and evaluate regression models.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training features
    X_test : pd.DataFrame or np.ndarray
        Test features
    y_train : pd.Series or np.ndarray
        Training target
    y_test : pd.Series or np.ndarray
        Test target
    feature_names : list
        Feature names (if None, uses column names or auto-generated)
    random_state : int
        Random state
    
    Returns:
    --------
    RegressionModelTrainer
        Trained trainer object
    """
    # Extract feature names if needed
    if feature_names is None:
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns.tolist()
        else:
            feature_names = [f"Feature_{i}" for i in range(X_train.shape[1])]
    
    # Initialize and train
    trainer = RegressionModelTrainer(random_state=random_state)
    trainer.initialize_models()
    
    # Scale data
    X_train_scaled, X_test_scaled = trainer.scale_data(X_train, X_test)
    
    # Train models
    trainer.train_models(X_train_scaled, y_train)
    
    # Evaluate
    results_df = trainer.evaluate_models(X_test_scaled, y_test)
    
    # Feature importance
    if feature_names:
        trainer.get_feature_importance(feature_names)
    
    return trainer, results_df
