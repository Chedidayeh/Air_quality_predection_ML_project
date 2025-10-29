"""
Data loading and preprocessing module for Air Quality dataset.

This module handles:
- Downloading dataset from Kaggle using kagglehub
- Loading CSV files
- Cleaning and handling missing values
- Basic data inspection
"""

import os
import pandas as pd
import numpy as np
import kagglehub


def download_dataset(dataset_name="rohanrao/air-quality-data-in-india"):
    """
    Download dataset from Kaggle using kagglehub API.
    
    Parameters:
    -----------
    dataset_name : str
        Kaggle dataset identifier (format: "owner/dataset-name")
    
    Returns:
    --------
    str
        Path to the downloaded dataset directory
    """
    print(f"Downloading dataset: {dataset_name}")
    path = kagglehub.dataset_download(dataset_name)
    print(f"Dataset downloaded successfully at: {path}")
    return path


def list_csv_files(data_dir):
    """
    List all CSV files in a directory.
    
    Parameters:
    -----------
    data_dir : str
        Path to the dataset directory
    
    Returns:
    --------
    list
        List of CSV filenames found in the directory
    """
    csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    print(f"CSV files found: {csv_files}")
    return csv_files


def load_and_inspect_data(file_path, display_info=True):
    """
    Load CSV file and perform quick inspection.
    
    Parameters:
    -----------
    file_path : str
        Path to the CSV file
    display_info : bool
        Whether to print inspection details
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    df = pd.read_csv(file_path)
    
    if display_info:
        print(f"Dataframe shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"\nFirst 5 rows:\n{df.head()}")
        print(f"\nMissing values per column:\n{df.isna().sum().sort_values(ascending=False)}")
        print(f"\nDescriptive statistics:\n{df.describe()}")
        print(f"\nData types:\n{df.info()}")
    
    return df


def load_city_day_data(data_dir, display_info=True):
    """
    Load city_day.csv specifically for daily AQI analysis.
    
    Parameters:
    -----------
    data_dir : str
        Path to the dataset directory
    display_info : bool
        Whether to print inspection details
    
    Returns:
    --------
    pd.DataFrame
        Loaded city_day dataframe
    """
    city_day_file = os.path.join(data_dir, 'city_day.csv')
    
    if not os.path.exists(city_day_file):
        raise FileNotFoundError(f"city_day.csv not found at {city_day_file}")
    
    df_city = load_and_inspect_data(city_day_file, display_info=display_info)
    
    # Parse date column
    if 'Date' in df_city.columns:
        df_city['Date'] = pd.to_datetime(df_city['Date'])
        print(f"\nDate range: {df_city['Date'].min()} to {df_city['Date'].max()}")
    
    return df_city


def detect_outliers_iqr(df, numeric_cols=None, multiplier=1.5, action='flag'):
    """
    Detect outliers using Interquartile Range (IQR) method.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    numeric_cols : list or None
        Numeric columns to check for outliers. If None, all numeric columns are used.
    multiplier : float
        IQR multiplier (default 1.5 for standard outliers, 3.0 for extreme outliers)
    action : str
        Action to take: 'flag' (mark outliers), 'remove' (delete rows), or 'clip' (cap values)
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with outliers handled
    dict
        Outlier statistics
    """
    df = df.copy()
    
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_stats = {}
    outlier_mask = pd.Series([False] * len(df), index=df.index)
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        col_outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = col_outliers.sum()
        
        if outlier_count > 0:
            outlier_stats[col] = {
                'count': outlier_count,
                'percentage': (outlier_count / len(df) * 100),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            outlier_mask |= col_outliers
    
    if action == 'flag':
        df['_outlier_flag'] = outlier_mask
        print(f"✓ Outlier detection complete (IQR method, multiplier={multiplier})")
        
    elif action == 'remove':
        rows_removed = outlier_mask.sum()
        df = df[~outlier_mask].reset_index(drop=True)
        print(f"✓ Removed {rows_removed} rows with outliers ({rows_removed/len(df.index)*100:.2f}%)")
        
    elif action == 'clip':
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - multiplier * IQR
            upper_bound = Q3 + multiplier * IQR
            df[col] = df[col].clip(lower_bound, upper_bound)
        print(f"✓ Clipped {len([c for c in numeric_cols if c in df.columns])} numeric columns to IQR bounds")
    
    if outlier_stats:
        print("\n  Outlier statistics:")
        for col, stats in outlier_stats.items():
            print(f"    {col}: {stats['count']} outliers ({stats['percentage']:.2f}%)")
    
    return df, outlier_stats


def detect_outliers_zscore(df, numeric_cols=None, threshold=3, action='flag'):
    """
    Detect outliers using Z-score method.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    numeric_cols : list or None
        Numeric columns to check for outliers. If None, all numeric columns are used.
    threshold : float
        Z-score threshold (default 3 for extreme outliers, 2.5 for moderate)
    action : str
        Action to take: 'flag' (mark outliers) or 'remove' (delete rows)
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with outliers handled
    dict
        Outlier statistics
    """
    from scipy import stats
    
    df = df.copy()
    
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_stats = {}
    outlier_mask = pd.Series([False] * len(df), index=df.index)
    
    for col in numeric_cols:
        z_scores = np.abs(stats.zscore(df[col].dropna()))
        col_outliers = np.abs(stats.zscore(df[col])) > threshold
        outlier_count = col_outliers.sum()
        
        if outlier_count > 0:
            outlier_stats[col] = {
                'count': outlier_count,
                'percentage': (outlier_count / len(df) * 100),
                'threshold': threshold
            }
            outlier_mask |= col_outliers
    
    if action == 'flag':
        df['_outlier_flag'] = outlier_mask
        print(f"✓ Outlier detection complete (Z-score method, threshold={threshold})")
        
    elif action == 'remove':
        rows_removed = outlier_mask.sum()
        df = df[~outlier_mask].reset_index(drop=True)
        print(f"✓ Removed {rows_removed} rows with outliers ({rows_removed/len(df)*100:.2f}%)")
    
    if outlier_stats:
        print("\n  Outlier statistics:")
        for col, stats_val in outlier_stats.items():
            print(f"    {col}: {stats_val['count']} outliers ({stats_val['percentage']:.2f}%)")
    
    return df, outlier_stats


def clean_data(df, numeric_strategy='median', categorical_strategy='mode', 
               handle_outliers=True, outlier_method='iqr', outlier_action='flag', outlier_multiplier=1.5):
    """
    Clean dataset by handling missing values and outliers.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with potential missing values and outliers
    numeric_strategy : str
        Strategy for numeric columns: 'median', 'mean', or 'drop'
    categorical_strategy : str
        Strategy for categorical columns: 'mode', 'drop', or 'constant'
    handle_outliers : bool
        Whether to detect and handle outliers (default True)
    outlier_method : str
        Method for outlier detection: 'iqr' (Interquartile Range) or 'zscore'
    outlier_action : str
        Action for outliers: 'flag' (mark with _outlier_flag), 'remove', or 'clip'
    outlier_multiplier : float
        Multiplier for IQR method (default 1.5, use 3.0 for extreme outliers)
    
    Returns:
    --------
    pd.DataFrame
        Cleaned dataframe with missing values and outliers handled
    """
    df = df.copy()
    
    print(f"Cleaning data using {numeric_strategy} for numeric, {categorical_strategy} for categorical...")
    
    # Handle numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_strategy == 'median':
        for col in numeric_cols:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  Filled {col} with median: {median_val:.2f}")
    
    elif numeric_strategy == 'mean':
        for col in numeric_cols:
            mean_val = df[col].mean()
            df[col].fillna(mean_val, inplace=True)
            print(f"  Filled {col} with mean: {mean_val:.2f}")
    
    # Handle categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    # Exclude Date columns
    categorical_cols = [col for col in categorical_cols if col != 'Date']
    
    if categorical_strategy == 'mode':
        for col in categorical_cols:
            mode_val = df[col].mode()[0] if len(df[col].mode()) > 0 else df[col].iloc[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  Filled {col} with mode: {mode_val}")
    
    print(f"\nMissing values after cleaning:\n{df.isna().sum()[df.isna().sum() > 0]}")
    
    # Handle outliers
    if handle_outliers:
        print(f"\nDetecting outliers using {outlier_method.upper()} method...")
        if outlier_method.lower() == 'iqr':
            df, outlier_stats = detect_outliers_iqr(
                df, 
                numeric_cols=numeric_cols, 
                multiplier=outlier_multiplier,
                action=outlier_action
            )
        elif outlier_method.lower() == 'zscore':
            df, outlier_stats = detect_outliers_zscore(
                df,
                numeric_cols=numeric_cols,
                threshold=3,
                action=outlier_action
            )
    
    return df


def save_processed_data(df, output_path, filename="processed_data.csv"):
    """
    Save processed dataframe to CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to save
    output_path : str
        Directory path to save the file
    filename : str
        Output filename
    
    Returns:
    --------
    str
        Full path to saved file
    """
    os.makedirs(output_path, exist_ok=True)
    full_path = os.path.join(output_path, filename)
    df.to_csv(full_path, index=False)
    print(f"Data saved to: {full_path}")
    return full_path
