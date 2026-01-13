"""
Linear Regression Model for Apple Stock Price Prediction
"""

import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

from data_loader import load_data, split_by_date, prepare_features
from metrics import (
    calculate_metrics, print_metrics, save_results,
    plot_predictions, plot_residuals, plot_feature_importance
)
from config import FEATURE_COLUMNS, RESULTS_DIR


def train_linear_regression():
    """Train and evaluate Linear Regression model"""
    
    print("="*60)
    print("LINEAR REGRESSION MODEL")
    print("="*60)
    
    # Load and prepare data
    print("\n1. Loading data...")
    df = load_data()
    train, val, test = split_by_date(df)
    data = prepare_features(train, val, test, scale=True)
    
    # Initialize and train model
    print("\n2. Training Linear Regression...")
    model = LinearRegression()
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
    print_metrics(train_metrics, "Linear Regression", "Train")
    print_metrics(val_metrics, "Linear Regression", "Validation")
    print_metrics(test_metrics, "Linear Regression", "Test")
    
    # Feature coefficients (as importance)
    print("\n4. Feature Coefficients:")
    coef_importance = np.abs(model.coef_)
    for name, coef in sorted(zip(FEATURE_COLUMNS, model.coef_), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {name}: {coef:.6f}")
    
    # Save results
    print("\n5. Saving results...")
    save_results(
        "Linear_Regression",
        train_metrics, val_metrics, test_metrics,
        predictions={
            "date": data["test_dates"],
            "actual": data["y_test"],
            "predicted": y_test_pred
        }
    )
    
    # Save model
    model_path = RESULTS_DIR / "linear_regression_model.joblib"
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    # Plots
    print("\n6. Generating plots...")
    plot_predictions(
        data["test_dates"], data["y_test"], y_test_pred,
        "Linear Regression", "Test"
    )
    plot_residuals(data["y_test"], y_test_pred, "Linear Regression")
    plot_feature_importance(FEATURE_COLUMNS, coef_importance, "Linear Regression")
    
    return model, test_metrics


if __name__ == "__main__":
    model, metrics = train_linear_regression()
