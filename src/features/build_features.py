"""
Feature engineering module for Air Quality dataset.

This module handles:
- Creating temporal features from date columns
- Encoding categorical variables
- Creating target variables and buckets
- Feature selection and preparation for modeling
"""

import pandas as pd
import numpy as np
import category_encoders as ce


def extract_temporal_features(df, date_col='Date'):
    """
    Extract temporal features from a date column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with date column
    date_col : str
        Name of the date column
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with new temporal features: year, month, day, weekday
    """
    df = df.copy()
    
    if date_col not in df.columns:
        raise ValueError(f"Column '{date_col}' not found in dataframe")
    
    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])
    
    # Extract temporal features
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['day'] = df[date_col].dt.day
    df['weekday'] = df[date_col].dt.weekday
    df['quarter'] = df[date_col].dt.quarter
    df['dayofyear'] = df[date_col].dt.dayofyear
    
    print("✓ Temporal features extracted: year, month, day, weekday, quarter, dayofyear")
    
    return df


def encode_categorical_features(df, categorical_cols, target_col=None, method='target'):
    """
    Encode categorical features using TargetEncoder or OneHotEncoder.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    categorical_cols : list
        List of categorical column names to encode
    target_col : str or None
        Target column for TargetEncoder (required if method='target')
    method : str
        Encoding method: 'target' (TargetEncoder) or 'onehot' (OneHotEncoder)
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with encoded categorical columns
    dict
        Dictionary of encoders for later transformation
    """
    df = df.copy()
    encoders = {}
    
    if method == 'target':
        if target_col is None or target_col not in df.columns:
            raise ValueError(f"target_col '{target_col}' is required for TargetEncoder")
        
        encoder = ce.TargetEncoder(cols=categorical_cols)
        for col in categorical_cols:
            encoder_instance = ce.TargetEncoder(cols=[col])
            df[f'{col}_encoded'] = encoder_instance.fit_transform(df[col], df[target_col])
            encoders[col] = encoder_instance
            print(f"✓ TargetEncoded: {col}")
    
    elif method == 'onehot':
        encoder = ce.OneHotEncoder(cols=categorical_cols, handle_unknown='return_nan')
        df_encoded = encoder.fit_transform(df[categorical_cols])
        df = pd.concat([df, df_encoded], axis=1)
        encoders['onehot'] = encoder
        print(f"✓ OneHotEncoded: {categorical_cols}")
    
    return df, encoders


def create_aqi_bucket(aqi_values):
    """
    Categorize AQI values into air quality buckets.
    
    Parameters:
    -----------
    aqi_values : pd.Series or array-like
        AQI values to categorize
    
    Returns:
    --------
    pd.Series
        Categorical AQI labels
    
    Categories:
    -----------
    - Good: AQI <= 50
    - Moderate: 50 < AQI <= 100
    - Poor: 100 < AQI <= 200
    - Very Poor: 200 < AQI <= 300
    - Severe: AQI > 300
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


def add_aqi_bucket_column(df, aqi_col='AQI', bucket_col='AQI_Bucket'):
    """
    Add AQI bucket classification to dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    aqi_col : str
        Name of the AQI column
    bucket_col : str
        Name for the new bucket column
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with new AQI_Bucket column
    """
    df = df.copy()
    df[bucket_col] = create_aqi_bucket(df[aqi_col])
    
    print(f"✓ AQI Bucket distribution:")
    print(df[bucket_col].value_counts())
    
    return df


def get_numeric_feature_columns(df, exclude_cols=None):
    """
    Get list of numeric feature columns, excluding specified columns.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    exclude_cols : list
        Columns to exclude (e.g., ['AQI', 'Date'])
    
    Returns:
    --------
    list
        List of numeric column names
    """
    if exclude_cols is None:
        exclude_cols = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    print(f"✓ Numeric features identified: {numeric_cols}")
    
    return numeric_cols


def prepare_features_for_modeling(df, feature_cols, target_col='AQI', 
                                  drop_cols=None):
    """
    Prepare features and target for modeling.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with all features
    feature_cols : list
        List of feature column names to use
    target_col : str
        Name of the target column
    drop_cols : list
        Additional columns to drop from features
    
    Returns:
    --------
    pd.DataFrame
        Features (X)
    pd.Series
        Target (y)
    """
    if drop_cols is None:
        drop_cols = []
    
    # Ensure feature columns exist
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        print(f"⚠ Warning: Missing columns: {missing_cols}")
    
    # Filter to existing columns
    feature_cols = [col for col in feature_cols if col in df.columns]
    
    # Remove target and dropped columns from features
    X_cols = [col for col in feature_cols if col not in [target_col] + drop_cols]
    
    X = df[X_cols]
    y = df[target_col]
    
    print(f"✓ Features shape: {X.shape}")
    print(f"✓ Target shape: {y.shape}")
    print(f"✓ Feature columns: {X_cols}")
    
    return X, y


def get_feature_statistics(df, feature_cols):
    """
    Get summary statistics for features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    feature_cols : list
        List of feature columns
    
    Returns:
    --------
    pd.DataFrame
        Statistics dataframe
    """
    return df[feature_cols].describe().round(3)


def check_feature_quality(df, feature_cols):
    """
    Check data quality of features (missing values, data types, etc.).
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    feature_cols : list
        List of feature columns
    
    Returns:
    --------
    pd.DataFrame
        Quality report
    """
    quality_report = pd.DataFrame({
        'Column': feature_cols,
        'Data_Type': [df[col].dtype for col in feature_cols],
        'Missing_Count': [df[col].isna().sum() for col in feature_cols],
        'Missing_Pct': [f"{(df[col].isna().sum() / len(df) * 100):.2f}%" for col in feature_cols],
        'Unique_Values': [df[col].nunique() for col in feature_cols],
        'Min': [df[col].min() if df[col].dtype in [np.float64, np.int64] else 'N/A' for col in feature_cols],
        'Max': [df[col].max() if df[col].dtype in [np.float64, np.int64] else 'N/A' for col in feature_cols],
    })
    
    return quality_report
