"""
Evaluation metrics and plotting utilities for model comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    mean_absolute_percentage_error
)
from typing import Dict, List
import json

from config import RESULTS_DIR


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive evaluation metrics"""
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100,
        "R2": r2_score(y_true, y_pred)
    }


def print_metrics(metrics: Dict[str, float], model_name: str, dataset: str = "Test"):
    """Print formatted metrics"""
    print(f"\n{'='*50}")
    print(f"{model_name} - {dataset} Set Results")
    print(f"{'='*50}")
    print(f"RMSE:  ${metrics['RMSE']:.4f}")
    print(f"MAE:   ${metrics['MAE']:.4f}")
    print(f"MAPE:  {metrics['MAPE']:.2f}%")
    print(f"R²:    {metrics['R2']:.4f}")


def save_results(
    model_name: str,
    train_metrics: Dict,
    val_metrics: Dict,
    test_metrics: Dict,
    predictions: Dict = None
):
    """Save model results to JSON file"""
    results = {
        "model": model_name,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics
    }
    
    filepath = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_results.json"
    with open(filepath, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {filepath}")
    
    # Save predictions if provided
    if predictions is not None:
        pred_filepath = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_predictions.csv"
        pd.DataFrame(predictions).to_csv(pred_filepath, index=False)
        print(f"Predictions saved to {pred_filepath}")


def plot_predictions(
    dates: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    dataset: str = "Test",
    save: bool = True
):
    """Plot actual vs predicted values"""
    plt.figure(figsize=(14, 6))
    
    plt.plot(dates, y_true, label="Actual", color="blue", alpha=0.7)
    plt.plot(dates, y_pred, label="Predicted", color="red", alpha=0.7)
    
    plt.title(f"{model_name} - {dataset} Set Predictions", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Close Price ($)", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save:
        filepath = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_{dataset.lower()}_predictions.png"
        plt.savefig(filepath, dpi=150)
        print(f"Plot saved to {filepath}")
    
    plt.show()


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save: bool = True
):
    """Plot residual analysis"""
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Residual distribution
    axes[0].hist(residuals, bins=50, edgecolor="black", alpha=0.7)
    axes[0].axvline(x=0, color="red", linestyle="--")
    axes[0].set_title("Residual Distribution")
    axes[0].set_xlabel("Residual ($)")
    axes[0].set_ylabel("Frequency")
    
    # Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[1].axhline(y=0, color="red", linestyle="--")
    axes[1].set_title("Residuals vs Predicted")
    axes[1].set_xlabel("Predicted Price ($)")
    axes[1].set_ylabel("Residual ($)")
    
    # Q-Q plot style: Actual vs Predicted
    axes[2].scatter(y_true, y_pred, alpha=0.5, s=10)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[2].plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect Fit")
    axes[2].set_title("Actual vs Predicted")
    axes[2].set_xlabel("Actual Price ($)")
    axes[2].set_ylabel("Predicted Price ($)")
    axes[2].legend()
    
    plt.suptitle(f"{model_name} - Error Analysis", fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save:
        filepath = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_residuals.png"
        plt.savefig(filepath, dpi=150, bbox_inches="tight")
        print(f"Residual plot saved to {filepath}")
    
    plt.show()


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    model_name: str,
    save: bool = True
):
    """Plot feature importance"""
    # Sort by importance
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices], align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.title(f"{model_name} - Feature Importance", fontsize=14)
    plt.xlabel("Feature")
    plt.ylabel("Importance")
    plt.tight_layout()
    
    if save:
        filepath = RESULTS_DIR / f"{model_name.lower().replace(' ', '_')}_feature_importance.png"
        plt.savefig(filepath, dpi=150)
        print(f"Feature importance plot saved to {filepath}")
    
    plt.show()
