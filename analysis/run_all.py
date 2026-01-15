"""
Run all models and generate comparison report
This is a convenience script to train all models in sequence
"""

import sys
from pathlib import Path

# Add analysis directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import RESULTS_DIR


def main():
    print("="*70)
    print("APPLE STOCK PRICE PREDICTION - FULL PIPELINE")
    print("="*70)
    
    # Ensure results directory exists
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 0. Market Comparison Analysis
    print("\n" + "="*70)
    print("STEP 0/5: Market Comparison (AAPL vs S&P 500)")
    print("="*70)
    from market_comparison import run_market_analysis
    run_market_analysis()
    
    # 1. Linear Regression
    print("\n" + "="*70)
    print("STEP 1/5: Linear Regression")
    print("="*70)
    from linear_regression import train_linear_regression
    train_linear_regression()
    
    # 2. Random Forest
    print("\n" + "="*70)
    print("STEP 2/5: Random Forest")
    print("="*70)
    from random_forest import train_random_forest
    train_random_forest(tune_hyperparameters=False)
    
    # 3. XGBoost
    print("\n" + "="*70)
    print("STEP 3/5: XGBoost")
    print("="*70)
    from xgboost_model import train_xgboost
    train_xgboost(tune_hyperparameters=False)
    
    # 4. LSTM
    print("\n" + "="*70)
    print("STEP 4/5: LSTM")
    print("="*70)
    from lstm_model import train_lstm
    train_lstm(use_bidirectional=False)
    
    # 5. Compare all models
    print("\n" + "="*70)
    print("STEP 5/5: Model Comparison")
    print("="*70)
    from compare_models import run_comparison
    run_comparison()
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print(f"Results saved to: {RESULTS_DIR}")
    print("="*70)


if __name__ == "__main__":
    main()
