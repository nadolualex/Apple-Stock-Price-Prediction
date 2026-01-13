"""
XGBoost Model for Apple Stock Price Prediction
"""

import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
import joblib

from data_loader import load_data, split_by_date, prepare_features
from metrics import (
    calculate_metrics, print_metrics, save_results,
    plot_predictions, plot_residuals, plot_feature_importance
)
from config import FEATURE_COLUMNS, RESULTS_DIR, RANDOM_STATE


def train_xgboost(tune_hyperparameters: bool = False):
    """Train and evaluate XGBoost model"""
    
    print("="*60)
    print("XGBOOST MODEL")
    print("="*60)
    
    # Load and prepare data
    print("\n1. Loading data...")
    df = load_data()
    train, val, test = split_by_date(df)
    # XGBoost doesn't require scaling
    data = prepare_features(train, val, test, scale=False)
    
    # Hyperparameter tuning (optional)
    if tune_hyperparameters:
        print("\n2. Tuning hyperparameters (this may take a while)...")
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7, 10],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.8, 0.9, 1.0],
            "colsample_bytree": [0.8, 0.9, 1.0]
        }
        
        xgb_model = xgb.XGBRegressor(
            random_state=RANDOM_STATE,
            objective="reg:squarederror"
        )
        grid_search = GridSearchCV(
            xgb_model, param_grid, cv=5, scoring="neg_mean_squared_error",
            n_jobs=-1, verbose=1
        )
        grid_search.fit(data["X_train"], data["y_train"])
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        model = grid_search.best_estimator_
    else:
        # Use reasonable default parameters
        print("\n2. Training XGBoost with default parameters...")
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
            eval_metric="rmse"
        )
        
        # Train with early stopping using validation set
        model.fit(
            data["X_train"], data["y_train"],
            eval_set=[(data["X_val"], data["y_val"])],
            verbose=False
        )
    
    # Predictions
    print("\n3. Making predictions...")
    y_train_pred = model.predict(data["X_train"])
    y_val_pred = model.predict(data["X_val"])
    y_test_pred = model.predict(data["X_test"])
    
    # Calculate metrics
    train_metrics = calculate_metrics(data["y_train"], y_train_pred)
    val_metrics = calculate_metrics(data["y_val"], y_val_pred)
    test_metrics = calculate_metrics(data["y_test"], y_test_pred)
    
    # Print results
    print_metrics(train_metrics, "XGBoost", "Train")
    print_metrics(val_metrics, "XGBoost", "Validation")
    print_metrics(test_metrics, "XGBoost", "Test")
    
    # Feature importance
    print("\n4. Feature Importance:")
    for name, imp in sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {imp:.4f}")
    
    # Save results
    print("\n5. Saving results...")
    save_results(
        "XGBoost",
        train_metrics, val_metrics, test_metrics,
        predictions={
            "date": data["test_dates"],
            "actual": data["y_test"],
            "predicted": y_test_pred
        }
    )
    
    # Save model
    model_path = RESULTS_DIR / "xgboost_model.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Plots
    print("\n6. Generating plots...")
    plot_predictions(
        data["test_dates"], data["y_test"], y_test_pred,
        "XGBoost", "Test"
    )
    plot_residuals(data["y_test"], y_test_pred, "XGBoost")
    plot_feature_importance(FEATURE_COLUMNS, model.feature_importances_, "XGBoost")
    
    return model, test_metrics


if __name__ == "__main__":
    # Set tune_hyperparameters=True for grid search (takes longer)
    model, metrics = train_xgboost(tune_hyperparameters=False)
