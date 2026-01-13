"""
Configuration file for ML models
Contains shared constants, paths, and utility functions
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTRACTION_DIR = PROJECT_ROOT / "extraction"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"
RESULTS_DIR = ANALYSIS_DIR / "results"

# Data file paths
FEATURES_DATASET = EXTRACTION_DIR / "aapl_features_dataset.csv"

# Create results directory if it doesn't exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Date splits for train/validation/test
TRAIN_END_DATE = "2022-12-31"
VAL_END_DATE = "2023-12-31"
# Test: 2024-01-01 onwards

# Feature columns (excluding Date and target)
FEATURE_COLUMNS = [
    "Open", "High", "Low", "Volume",
    "Daily_Return", "Volatility_10", "RSI_14",
    "EMA_26", "BB_percent", "HL_Range",
    "Is_Holiday_Season", "Is_January_Effect"
]

# Target column
TARGET_COLUMN = "Close"

# LSTM specific settings
LSTM_SEQUENCE_LENGTH = 60  # Use 60 days of history
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32

# Random seed for reproducibility
RANDOM_STATE = 42
