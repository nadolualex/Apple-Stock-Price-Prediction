"""
Model Comparison Script
Runs all models and compares their performance
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config import RESULTS_DIR


def load_all_results() -> dict:
    """Load results from all model JSON files"""
    results = {}
    result_files = list(RESULTS_DIR.glob("*_results.json"))
    
    for file in result_files:
        with open(file, "r") as f:
            data = json.load(f)
            results[data["model"]] = data
    
    return results


def create_comparison_table(results: dict) -> pd.DataFrame:
    """Create a comparison DataFrame with all metrics"""
    rows = []
    
    for model_name, data in results.items():
        for split in ["train", "val", "test"]:
            metrics = data[f"{split}_metrics"]
            rows.append({
                "Model": model_name.replace("_", " "),
                "Dataset": split.capitalize(),
                "RMSE": metrics["RMSE"],
                "MAE": metrics["MAE"],
                "MAPE (%)": metrics["MAPE"],
                "R²": metrics["R2"]
            })
    
    df = pd.DataFrame(rows)
    return df


def plot_metric_comparison(results: dict, metric: str, save: bool = True):
    """Plot comparison bar chart for a specific metric"""
    models = []
    train_vals = []
    val_vals = []
    test_vals = []
    
    for model_name, data in results.items():
        models.append(model_name.replace("_", " "))
        train_vals.append(data["train_metrics"][metric])
        val_vals.append(data["val_metrics"][metric])
        test_vals.append(data["test_metrics"][metric])
    
    x = np.arange(len(models))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    bars1 = ax.bar(x - width, train_vals, width, label="Train", alpha=0.8)
    bars2 = ax.bar(x, val_vals, width, label="Validation", alpha=0.8)
    bars3 = ax.bar(x + width, test_vals, width, label="Test", alpha=0.8)
    
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.set_title(f"Model Comparison - {metric}", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}",
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha="center", va="bottom", fontsize=8)
    
    plt.tight_layout()
    
    if save:
        plt.savefig(RESULTS_DIR / f"comparison_{metric.lower()}.png", dpi=150)
    
    plt.show()


def plot_all_predictions(save: bool = True):
    """Plot predictions from all models on the same chart"""
    pred_files = list(RESULTS_DIR.glob("*_predictions.csv"))
    
    if not pred_files:
        print("No prediction files found!")
        return
    
    plt.figure(figsize=(16, 8))
    
    colors = ["blue", "green", "orange", "purple", "red"]
    
    # Load and plot actual values first
    first_df = pd.read_csv(pred_files[0], parse_dates=["date"])
    plt.plot(first_df["date"], first_df["actual"], 
             label="Actual", color="black", linewidth=2, alpha=0.8)
    
    # Plot predictions from each model
    for i, file in enumerate(pred_files):
        df = pd.read_csv(file, parse_dates=["date"])
        model_name = file.stem.replace("_predictions", "").replace("_", " ").title()
        plt.plot(df["date"], df["predicted"], 
                label=f"{model_name} Pred", 
                color=colors[i % len(colors)], 
                alpha=0.7, linestyle="--")
    
    plt.title("All Models - Test Set Predictions Comparison", fontsize=14)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Close Price ($)", fontsize=12)
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save:
        plt.savefig(RESULTS_DIR / "all_models_predictions.png", dpi=150)
    
    plt.show()


def plot_error_comparison(results: dict, save: bool = True):
    """Create a heatmap of test set errors"""
    metrics = ["RMSE", "MAE", "MAPE", "R2"]
    models = list(results.keys())
    
    data = []
    for model in models:
        row = [results[model]["test_metrics"][m] for m in metrics]
        data.append(row)
    
    df = pd.DataFrame(data, index=[m.replace("_", " ") for m in models], columns=metrics)
    
    # Normalize for visualization (different scales)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # RMSE and MAE (lower is better)
    sns.barplot(data=df[["RMSE", "MAE"]].reset_index().melt(id_vars="index"),
                x="index", y="value", hue="variable", ax=axes[0])
    axes[0].set_title("Test Set Error Metrics (Lower is Better)")
    axes[0].set_xlabel("Model")
    axes[0].set_ylabel("Value ($)")
    axes[0].tick_params(axis="x", rotation=15)
    
    # R² (higher is better)
    sns.barplot(data=df[["R2"]].reset_index().melt(id_vars="index"),
                x="index", y="value", hue="variable", ax=axes[1], palette="Greens_d")
    axes[1].set_title("Test Set R² Score (Higher is Better)")
    axes[1].set_xlabel("Model")
    axes[1].set_ylabel("R²")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend().remove()
    
    plt.tight_layout()
    
    if save:
        plt.savefig(RESULTS_DIR / "error_comparison.png", dpi=150)
    
    plt.show()


def generate_summary_report(results: dict):
    """Generate a text summary of model comparison"""
    print("\n" + "="*70)
    print("MODEL COMPARISON SUMMARY")
    print("="*70)
    
    # Find best model for each metric on test set
    best_rmse = min(results.items(), key=lambda x: x[1]["test_metrics"]["RMSE"])
    best_mae = min(results.items(), key=lambda x: x[1]["test_metrics"]["MAE"])
    best_mape = min(results.items(), key=lambda x: x[1]["test_metrics"]["MAPE"])
    best_r2 = max(results.items(), key=lambda x: x[1]["test_metrics"]["R2"])
    
    print("\nBest Models by Metric (Test Set):")
    print(f"  • Lowest RMSE:  {best_rmse[0]} (${best_rmse[1]['test_metrics']['RMSE']:.4f})")
    print(f"  • Lowest MAE:   {best_mae[0]} (${best_mae[1]['test_metrics']['MAE']:.4f})")
    print(f"  • Lowest MAPE:  {best_mape[0]} ({best_mape[1]['test_metrics']['MAPE']:.2f}%)")
    print(f"  • Highest R²:   {best_r2[0]} ({best_r2[1]['test_metrics']['R2']:.4f})")
    
    # Overall ranking (simple average rank)
    print("\n" + "-"*70)
    print("Test Set Results Table:")
    print("-"*70)
    
    comparison_df = create_comparison_table(results)
    test_df = comparison_df[comparison_df["Dataset"] == "Test"].copy()
    test_df = test_df.drop("Dataset", axis=1)
    test_df = test_df.set_index("Model")
    
    # Sort by RMSE (most common comparison metric)
    test_df = test_df.sort_values("RMSE")
    
    print(test_df.to_string())
    
    # Save comparison table
    comparison_df.to_csv(RESULTS_DIR / "model_comparison_table.csv", index=False)
    print(f"\nComparison table saved to {RESULTS_DIR / 'model_comparison_table.csv'}")
    
    return test_df


def run_comparison():
    """Run the full model comparison"""
    print("\nLoading results from all models...")
    results = load_all_results()
    
    if not results:
        print("No results found! Please run individual model scripts first.")
        print("  python linear_regression.py")
        print("  python random_forest.py")
        print("  python xgboost_model.py")
        print("  python lstm_model.py")
        return
    
    print(f"Found results for: {list(results.keys())}")
    
    # Generate summary
    summary_df = generate_summary_report(results)
    
    # Create visualizations
    print("\nGenerating comparison visualizations...")
    
    plot_metric_comparison(results, "RMSE")
    plot_metric_comparison(results, "MAE")
    plot_metric_comparison(results, "R2")
    plot_error_comparison(results)
    plot_all_predictions()
    
    print("\n" + "="*70)
    print("Comparison complete! All plots saved to:", RESULTS_DIR)
    print("="*70)
    
    return summary_df


if __name__ == "__main__":
    run_comparison()
