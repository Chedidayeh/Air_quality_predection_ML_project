"""
Model prediction and classification module.

This module handles:
- Classification model training
- AQI bucket predictions
- Model evaluation for classification
- Prediction utilities for new data
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                            recall_score, confusion_matrix, classification_report)


class ClassificationModelTrainer:
    """
    Trainer for classification models for AQI bucket prediction.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the classifier trainer.
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        """
        self.random_state = random_state
        self.model = None
        self.class_labels = ['Good', 'Moderate', 'Poor', 'Very Poor', 'Severe']
        self.metrics = {}
        self.predictions = None
    
    def initialize_classifier(self, n_estimators=200):
        """
        Initialize Random Forest classifier.
        
        Parameters:
        -----------
        n_estimators : int
            Number of trees in the forest
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        print(f"✓ Random Forest Classifier initialized (n_estimators={n_estimators})")
    
    def train_classifier(self, X_train, y_train):
        """
        Train the classifier.
        
        Parameters:
        -----------
        X_train : pd.DataFrame or np.ndarray
            Training features
        y_train : pd.Series or np.ndarray
            Training labels
        """
        if self.model is None:
            self.initialize_classifier()
        
        print("Training classification model...", end=" ")
        self.model.fit(X_train, y_train)
        print("✓ Done")
    
    def predict(self, X_test):
        """
        Make predictions on test data.
        
        Parameters:
        -----------
        X_test : pd.DataFrame or np.ndarray
            Test features
        
        Returns:
        --------
        np.ndarray
            Predicted class labels
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_classifier() first.")
        
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        """
        Get prediction probabilities.
        
        Parameters:
        -----------
        X_test : pd.DataFrame or np.ndarray
            Test features
        
        Returns:
        --------
        np.ndarray
            Probability estimates for each class
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train_classifier() first.")
        
        return self.model.predict_proba(X_test)
    
    def evaluate_classifier(self, X_test, y_test):
        """
        Evaluate classifier on test set.
        
        Parameters:
        -----------
        X_test : pd.DataFrame or np.ndarray
            Test features
        y_test : pd.Series or np.ndarray
            Test labels
        
        Returns:
        --------
        dict
            Evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATING CLASSIFICATION MODEL")
        print("="*60)
        
        y_pred = self.predict(X_test)
        self.predictions = y_pred
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        
        self.metrics = {
            'accuracy': accuracy,
            'f1_weighted': f1,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'y_pred': y_pred,
            'y_test': y_test
        }
        
        print(f"\nAccuracy:         {accuracy:.4f}")
        print(f"Weighted F1-Score: {f1:.4f}")
        print(f"Weighted Precision: {precision:.4f}")
        print(f"Weighted Recall:   {recall:.4f}")
        
        # Print detailed classification report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        print(classification_report(y_test, y_pred, zero_division=0))
        
        return self.metrics
    
    def get_confusion_matrix(self, y_test=None):
        """
        Get confusion matrix.
        
        Parameters:
        -----------
        y_test : pd.Series or np.ndarray
            True labels (if None, uses stored y_test)
        
        Returns:
        --------
        np.ndarray
            Confusion matrix
        """
        if y_test is None:
            if 'y_test' not in self.metrics:
                raise ValueError("y_test not available. Call evaluate_classifier() first.")
            y_test = self.metrics['y_test']
        
        if self.predictions is None:
            raise ValueError("Predictions not available. Call evaluate_classifier() first.")
        
        cm = confusion_matrix(y_test, self.predictions, labels=self.class_labels)
        return cm
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance from the classifier.
        
        Parameters:
        -----------
        feature_names : list
            Feature names
        
        Returns:
        --------
        pd.DataFrame
            Feature importance dataframe
        """
        if self.model is None:
            raise ValueError("Model not trained yet.")
        
        importances = self.model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        
        print(f"\n✓ Top 10 Important Features (Classification):")
        print(feature_importance_df.head(10).to_string(index=False))
        
        return feature_importance_df
    
    def save_model(self, output_dir="models", model_name=None):
        """
        Save trained classifier to disk.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save model
        model_name : str
            Custom model filename
        
        Returns:
        --------
        str
            Path to saved model
        """
        if self.model is None:
            print("⚠ No model trained yet.")
            return None
        
        os.makedirs(output_dir, exist_ok=True)
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"aqi_classifier_{timestamp}"
        
        model_path = os.path.join(output_dir, f"{model_name}.pkl")
        joblib.dump(self.model, model_path)
        
        print(f"✓ Classification model saved: {model_path}")
        
        return model_path
    
    def load_model(self, model_path):
        """
        Load a trained classifier from disk.
        
        Parameters:
        -----------
        model_path : str
            Path to saved model
        """
        self.model = joblib.load(model_path)
        print(f"✓ Classification model loaded: {model_path}")
    
    @staticmethod
    def regression_to_bucket(aqi_values):
        """
        Convert regression AQI predictions to AQI buckets.
        
        Parameters:
        -----------
        aqi_values : pd.Series or np.ndarray
            AQI values from regression model
        
        Returns:
        --------
        pd.Series
            AQI bucket labels
        """
        def categorize_aqi(aqi):
            if pd.isna(aqi):
                return None
            elif aqi <= 50:
                return 'Good'
            elif aqi <= 100:
                return 'Moderate'
            elif aqi <= 200:
                return 'Poor'
            elif aqi <= 300:
                return 'Very Poor'
            else:
                return 'Severe'
        
        return pd.Series(aqi_values).apply(categorize_aqi)


def compare_regression_vs_classification(y_true, y_pred_regression, 
                                         y_pred_classification):
    """
    Compare predictions from regression model (converted to buckets) 
    vs direct classification model.
    
    Parameters:
    -----------
    y_true : pd.Series or np.ndarray
        True labels
    y_pred_regression : pd.Series or np.ndarray
        Regression predictions (AQI values)
    y_pred_classification : pd.Series or np.ndarray
        Classification predictions (bucket labels)
    
    Returns:
    --------
    float
        Agreement percentage between the two approaches
    """
    # Convert regression predictions to buckets
    y_pred_reg_bucket = ClassificationModelTrainer.regression_to_bucket(y_pred_regression)
    
    # Compare with classification predictions
    agreement = (y_pred_reg_bucket == y_pred_classification).mean()
    
    print(f"\n✓ Comparison: Regression (bucketed) vs Classification")
    print(f"  Agreement: {agreement:.2%}")
    print(f"  Disagreement: {(1-agreement):.2%}")
    
    return agreement


def train_and_evaluate_classification(X_train, X_test, y_train, y_test,
                                     feature_names=None, random_state=42):
    """
    Convenience function to train and evaluate classification model.
    
    Parameters:
    -----------
    X_train : pd.DataFrame or np.ndarray
        Training features
    X_test : pd.DataFrame or np.ndarray
        Test features
    y_train : pd.Series or np.ndarray
        Training labels
    y_test : pd.Series or np.ndarray
        Test labels
    feature_names : list
        Feature names
    random_state : int
        Random state
    
    Returns:
    --------
    ClassificationModelTrainer
        Trained classifier object
    dict
        Evaluation metrics
    """
    # Extract feature names if needed
    if feature_names is None:
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns.tolist()
        else:
            feature_names = [f"Feature_{i}" for i in range(X_train.shape[1])]
    
    # Initialize and train
    clf_trainer = ClassificationModelTrainer(random_state=random_state)
    clf_trainer.initialize_classifier()
    clf_trainer.train_classifier(X_train, y_train)
    
    # Evaluate
    metrics = clf_trainer.evaluate_classifier(X_test, y_test)
    
    # Feature importance
    if feature_names:
        clf_trainer.get_feature_importance(feature_names)
    
    return clf_trainer, metrics
