"""
Data loading and preprocessing utilities for ML models
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Dict

from config import (
    FEATURES_DATASET, FEATURE_COLUMNS, TARGET_COLUMN,
    TRAIN_END_DATE, VAL_END_DATE, RANDOM_STATE
)


def load_data() -> pd.DataFrame:
    """Load the features dataset"""
    df = pd.read_csv(FEATURES_DATASET, parse_dates=["Date"])
    # Skip the second row if it contains "AAPL" values (yfinance artifact)
    if df.iloc[0]["Open"] == "AAPL" or pd.isna(df.iloc[0]["Date"]):
        df = df.iloc[1:].copy()
    # Ensure numeric columns are properly typed
    numeric_cols = ["Open", "High", "Low", "Close", "Volume", "Daily_Return", 
                    "Volatility_10", "RSI_14", "EMA_26", "BB_percent", "HL_Range",
                    "Is_Holiday_Season", "Is_January_Effect"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def split_by_date(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by date:
    - Train: 2010-2022
    - Validation: 2023
    - Test: 2024-2025
    """
    train = df[df["Date"] <= TRAIN_END_DATE].copy()
    val = df[(df["Date"] > TRAIN_END_DATE) & (df["Date"] <= VAL_END_DATE)].copy()
    test = df[df["Date"] > VAL_END_DATE].copy()
    
    print(f"Train set: {len(train)} samples ({train['Date'].min()} to {train['Date'].max()})")
    print(f"Validation set: {len(val)} samples ({val['Date'].min()} to {val['Date'].max()})")
    print(f"Test set: {len(test)} samples ({test['Date'].min()} to {test['Date'].max()})")
    
    return train, val, test


def prepare_features(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    scale: bool = True
) -> Dict:
    """
    Prepare feature matrices and target vectors
    Optionally scale features using StandardScaler
    """
    X_train = train[FEATURE_COLUMNS].values
    y_train = train[TARGET_COLUMN].values
    
    X_val = val[FEATURE_COLUMNS].values
    y_val = val[TARGET_COLUMN].values
    
    X_test = test[FEATURE_COLUMNS].values
    y_test = test[TARGET_COLUMN].values
    
    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
    
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "scaler": scaler,
        "train_dates": train["Date"].values,
        "val_dates": val["Date"].values,
        "test_dates": test["Date"].values
    }


def prepare_sequences_for_lstm(
    df: pd.DataFrame,
    sequence_length: int = 60,
    train_end: str = TRAIN_END_DATE,
    val_end: str = VAL_END_DATE
) -> Dict:
    """
    Prepare sequential data for LSTM model
    Creates sliding windows of sequence_length days
    """
    # Use all numeric columns for LSTM
    feature_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    data = df[feature_cols].values
    dates = df["Date"].values
    
    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    # Create sequences
    X, y, seq_dates = [], [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i-sequence_length:i])
        y.append(scaled_data[i, -1])  # Close price is last column
        seq_dates.append(dates[i])
    
    X = np.array(X)
    y = np.array(y)
    seq_dates = np.array(seq_dates)
    
    # Split by date
    train_mask = seq_dates <= np.datetime64(train_end)
    val_mask = (seq_dates > np.datetime64(train_end)) & (seq_dates <= np.datetime64(val_end))
    test_mask = seq_dates > np.datetime64(val_end)
    
    # Create target scaler for inverse transform
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(df[[TARGET_COLUMN]].values)
    
    return {
        "X_train": X[train_mask], "y_train": y[train_mask],
        "X_val": X[val_mask], "y_val": y[val_mask],
        "X_test": X[test_mask], "y_test": y[test_mask],
        "scaler": scaler,
        "target_scaler": target_scaler,
        "train_dates": seq_dates[train_mask],
        "val_dates": seq_dates[val_mask],
        "test_dates": seq_dates[test_mask]
    }


if __name__ == "__main__":
    # Test data loading
    df = load_data()
    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print(f"\nFeatures: {FEATURE_COLUMNS}")
    
    train, val, test = split_by_date(df)
    data = prepare_features(train, val, test)
    
    print(f"\nX_train shape: {data['X_train'].shape}")
    print(f"X_val shape: {data['X_val'].shape}")
    print(f"X_test shape: {data['X_test'].shape}")
