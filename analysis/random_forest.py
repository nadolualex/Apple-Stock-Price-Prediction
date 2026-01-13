"""
Random Forest Model for Apple Stock Price Prediction
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import joblib

from data_loader import load_data, split_by_date, prepare_features
from metrics import (
    calculate_metrics, print_metrics, save_results,
    plot_predictions, plot_residuals, plot_feature_importance
)
from config import FEATURE_COLUMNS, RESULTS_DIR, RANDOM_STATE


def train_random_forest(tune_hyperparameters: bool = False):
    """Train and evaluate Random Forest model"""
    
    print("="*60)
    print("RANDOM FOREST MODEL")
    print("="*60)
    
    # Load and prepare data
    print("\n1. Loading data...")
    df = load_data()
    train, val, test = split_by_date(df)
    # Random Forest doesn't require scaling
    data = prepare_features(train, val, test, scale=False)
    
    # Hyperparameter tuning (optional)
    if tune_hyperparameters:
        print("\n2. Tuning hyperparameters (this may take a while)...")
        param_grid = {
            "n_estimators": [100, 200, 300],
            "max_depth": [10, 20, 30, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        }
        
        rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        grid_search = GridSearchCV(
            rf, param_grid, cv=5, scoring="neg_mean_squared_error",
            n_jobs=-1, verbose=1
        )
        grid_search.fit(data["X_train"], data["y_train"])
        
        print(f"\nBest parameters: {grid_search.best_params_}")
        model = grid_search.best_estimator_
    else:
        # Use reasonable default parameters
        print("\n2. Training Random Forest with default parameters...")
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(data["X_train"], data["y_train"])
    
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
    print_metrics(train_metrics, "Random Forest", "Train")
    print_metrics(val_metrics, "Random Forest", "Validation")
    print_metrics(test_metrics, "Random Forest", "Test")
    
    # Feature importance
    print("\n4. Feature Importance:")
    for name, imp in sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {imp:.4f}")
    
    # Save results
    print("\n5. Saving results...")
    save_results(
        "Random_Forest",
        train_metrics, val_metrics, test_metrics,
        predictions={
            "date": data["test_dates"],
            "actual": data["y_test"],
            "predicted": y_test_pred
        }
    )
    
    # Save model
    model_path = RESULTS_DIR / "random_forest_model.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Plots
    print("\n6. Generating plots...")
    plot_predictions(
        data["test_dates"], data["y_test"], y_test_pred,
        "Random Forest", "Test"
    )
    plot_residuals(data["y_test"], y_test_pred, "Random Forest")
    plot_feature_importance(FEATURE_COLUMNS, model.feature_importances_, "Random Forest")
    
    return model, test_metrics


if __name__ == "__main__":
    # Set tune_hyperparameters=True for grid search (takes longer)
    model, metrics = train_random_forest(tune_hyperparameters=False)
