"""
Market Comparison Analysis: Apple (AAPL) vs S&P 500 (^GSPC)
Analyzes whether Apple stock follows or outperforms the market trend
"""

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime

from config import RESULTS_DIR, TRAIN_END_DATE, VAL_END_DATE

# Create market analysis results directory
MARKET_RESULTS_DIR = RESULTS_DIR / "market_analysis"
MARKET_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def download_market_data(start_date: str = "2010-01-01", end_date: str = None) -> pd.DataFrame:
    """Download both AAPL and S&P 500 data"""
    print("Downloading AAPL and S&P 500 data...")
    
    # Download AAPL
    aapl = yf.download("AAPL", start=start_date, end=end_date, interval="1d", progress=False)
    aapl = aapl[["Close"]].copy()
    aapl.columns = ["AAPL"]
    
    # Download S&P 500
    sp500 = yf.download("^GSPC", start=start_date, end=end_date, interval="1d", progress=False)
    sp500 = sp500[["Close"]].copy()
    sp500.columns = ["SP500"]
    
    # Merge on date
    df = pd.merge(aapl, sp500, left_index=True, right_index=True, how="inner")
    df = df.dropna()
    
    # Calculate daily returns
    df["AAPL_Return"] = df["AAPL"].pct_change()
    df["SP500_Return"] = df["SP500"].pct_change()
    
    # Calculate cumulative returns (normalized to start at 100)
    df["AAPL_Normalized"] = 100 * (1 + df["AAPL_Return"]).cumprod()
    df["SP500_Normalized"] = 100 * (1 + df["SP500_Return"]).cumprod()
    
    # Fix first row
    df.loc[df.index[0], "AAPL_Normalized"] = 100
    df.loc[df.index[0], "SP500_Normalized"] = 100
    
    df = df.dropna()
    
    print(f"Data range: {df.index.min()} to {df.index.max()}")
    print(f"Total trading days: {len(df)}")
    
    return df


def calculate_beta(df: pd.DataFrame, window: int = 252) -> pd.Series:
    """
    Calculate rolling Beta of AAPL relative to S&P 500
    Beta > 1: More volatile than market
    Beta < 1: Less volatile than market
    Beta = 1: Moves with market
    """
    covariance = df["AAPL_Return"].rolling(window).cov(df["SP500_Return"])
    market_variance = df["SP500_Return"].rolling(window).var()
    beta = covariance / market_variance
    return beta


def calculate_alpha(df: pd.DataFrame, window: int = 252, risk_free_rate: float = 0.02) -> pd.Series:
    """
    Calculate rolling Alpha (Jensen's Alpha)
    Alpha > 0: Outperforming market (risk-adjusted)
    Alpha < 0: Underperforming market
    """
    beta = calculate_beta(df, window)
    
    # Annualized returns
    aapl_annual = df["AAPL_Return"].rolling(window).mean() * 252
    sp500_annual = df["SP500_Return"].rolling(window).mean() * 252
    
    # Alpha = Actual Return - Expected Return (CAPM)
    alpha = aapl_annual - (risk_free_rate + beta * (sp500_annual - risk_free_rate))
    return alpha


def calculate_correlation(df: pd.DataFrame, window: int = 60) -> pd.Series:
    """Calculate rolling correlation between AAPL and S&P 500 returns"""
    return df["AAPL_Return"].rolling(window).corr(df["SP500_Return"])


def calculate_relative_strength(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Calculate Relative Strength of AAPL vs S&P 500
    RS > 1: AAPL outperforming
    RS < 1: AAPL underperforming
    """
    aapl_perf = df["AAPL"].pct_change(window)
    sp500_perf = df["SP500"].pct_change(window)
    
    # Relative strength ratio
    rs = (1 + aapl_perf) / (1 + sp500_perf)
    return rs


def analyze_by_period(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze performance by different time periods"""
    periods = {
        "Full Period (2010-2025)": (df.index.min(), df.index.max()),
        "Training (2010-2022)": (df.index.min(), TRAIN_END_DATE),
        "Validation (2023)": (TRAIN_END_DATE, VAL_END_DATE),
        "Test (2024-2025)": (VAL_END_DATE, df.index.max()),
        "COVID Crash (Feb-Mar 2020)": ("2020-02-01", "2020-03-31"),
        "Post-COVID Rally (2020-2021)": ("2020-04-01", "2021-12-31"),
        "2022 Bear Market": ("2022-01-01", "2022-12-31"),
        "2023 Recovery": ("2023-01-01", "2023-12-31"),
        "Recent (2024-2025)": ("2024-01-01", df.index.max()),
    }
    
    results = []
    for period_name, (start, end) in periods.items():
        mask = (df.index >= start) & (df.index <= end)
        period_df = df[mask]
        
        if len(period_df) < 10:
            continue
        
        # Calculate metrics
        aapl_return = (period_df["AAPL"].iloc[-1] / period_df["AAPL"].iloc[0] - 1) * 100
        sp500_return = (period_df["SP500"].iloc[-1] / period_df["SP500"].iloc[0] - 1) * 100
        outperformance = aapl_return - sp500_return
        
        correlation = period_df["AAPL_Return"].corr(period_df["SP500_Return"])
        
        # Calculate Beta for period
        cov = period_df["AAPL_Return"].cov(period_df["SP500_Return"])
        var = period_df["SP500_Return"].var()
        beta = cov / var if var > 0 else np.nan
        
        results.append({
            "Period": period_name,
            "AAPL Return (%)": aapl_return,
            "S&P 500 Return (%)": sp500_return,
            "Outperformance (%)": outperformance,
            "Correlation": correlation,
            "Beta": beta,
            "Trading Days": len(period_df)
        })
    
    return pd.DataFrame(results)


def plot_price_comparison(df: pd.DataFrame):
    """Plot AAPL vs S&P 500 price comparison"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Normalized prices (both starting at 100)
    axes[0].plot(df.index, df["AAPL_Normalized"], label="Apple (AAPL)", color="blue", linewidth=1.5)
    axes[0].plot(df.index, df["SP500_Normalized"], label="S&P 500", color="red", linewidth=1.5, alpha=0.7)
    axes[0].set_title("AAPL vs S&P 500 - Cumulative Returns (Normalized to 100)", fontsize=14)
    axes[0].set_ylabel("Normalized Price (Start = 100)")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)
    
    # Add period markers
    for date, label in [(TRAIN_END_DATE, "Train End"), (VAL_END_DATE, "Val End")]:
        axes[0].axvline(pd.Timestamp(date), color="gray", linestyle="--", alpha=0.5)
        axes[0].text(pd.Timestamp(date), axes[0].get_ylim()[1] * 0.95, label, rotation=90, va="top")
    
    # Plot 2: Relative performance (AAPL / SP500)
    relative_perf = df["AAPL_Normalized"] / df["SP500_Normalized"]
    axes[1].plot(df.index, relative_perf, color="green", linewidth=1.5)
    axes[1].axhline(y=1, color="black", linestyle="--", alpha=0.5)
    axes[1].fill_between(df.index, 1, relative_perf, where=(relative_perf > 1), 
                         color="green", alpha=0.3, label="AAPL Outperforming")
    axes[1].fill_between(df.index, 1, relative_perf, where=(relative_perf < 1), 
                         color="red", alpha=0.3, label="AAPL Underperforming")
    axes[1].set_title("Relative Performance: AAPL vs S&P 500", fontsize=14)
    axes[1].set_ylabel("Relative Strength (AAPL / S&P 500)")
    axes[1].set_xlabel("Date")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(MARKET_RESULTS_DIR / "price_comparison.png", dpi=150)
    print(f"Saved: {MARKET_RESULTS_DIR / 'price_comparison.png'}")
    plt.show()


def plot_returns_analysis(df: pd.DataFrame):
    """Plot returns correlation and distribution"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Scatter plot of returns
    axes[0, 0].scatter(df["SP500_Return"] * 100, df["AAPL_Return"] * 100, alpha=0.3, s=10)
    
    # Add regression line
    slope, intercept, r_value, p_value, std_err = stats.linregress(
        df["SP500_Return"].dropna() * 100, 
        df["AAPL_Return"].dropna() * 100
    )
    x_line = np.linspace(df["SP500_Return"].min() * 100, df["SP500_Return"].max() * 100, 100)
    axes[0, 0].plot(x_line, slope * x_line + intercept, color="red", linewidth=2, 
                    label=f"β={slope:.2f}, R²={r_value**2:.3f}")
    axes[0, 0].axhline(y=0, color="black", linestyle="--", alpha=0.3)
    axes[0, 0].axvline(x=0, color="black", linestyle="--", alpha=0.3)
    axes[0, 0].set_xlabel("S&P 500 Daily Return (%)")
    axes[0, 0].set_ylabel("AAPL Daily Return (%)")
    axes[0, 0].set_title("Returns Correlation: AAPL vs S&P 500")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Rolling correlation
    rolling_corr = calculate_correlation(df, window=60)
    axes[0, 1].plot(df.index, rolling_corr, color="purple", linewidth=1)
    axes[0, 1].axhline(y=rolling_corr.mean(), color="red", linestyle="--", 
                       label=f"Mean: {rolling_corr.mean():.3f}")
    axes[0, 1].fill_between(df.index, 0, rolling_corr, alpha=0.3)
    axes[0, 1].set_title("60-Day Rolling Correlation")
    axes[0, 1].set_ylabel("Correlation")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Rolling Beta
    rolling_beta = calculate_beta(df, window=252)
    axes[1, 0].plot(df.index, rolling_beta, color="orange", linewidth=1)
    axes[1, 0].axhline(y=1, color="black", linestyle="--", label="β=1 (Market)")
    axes[1, 0].axhline(y=rolling_beta.mean(), color="red", linestyle="--", 
                       label=f"Mean β: {rolling_beta.mean():.2f}")
    axes[1, 0].fill_between(df.index, 1, rolling_beta, where=(rolling_beta > 1), 
                           color="red", alpha=0.3)
    axes[1, 0].fill_between(df.index, 1, rolling_beta, where=(rolling_beta < 1), 
                           color="green", alpha=0.3)
    axes[1, 0].set_title("252-Day Rolling Beta (AAPL Volatility vs Market)")
    axes[1, 0].set_ylabel("Beta")
    axes[1, 0].set_xlabel("Date")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Returns distribution comparison
    axes[1, 1].hist(df["AAPL_Return"].dropna() * 100, bins=100, alpha=0.5, 
                    label=f"AAPL (σ={df['AAPL_Return'].std()*100:.2f}%)", density=True)
    axes[1, 1].hist(df["SP500_Return"].dropna() * 100, bins=100, alpha=0.5, 
                    label=f"S&P 500 (σ={df['SP500_Return'].std()*100:.2f}%)", density=True)
    axes[1, 1].set_title("Daily Returns Distribution")
    axes[1, 1].set_xlabel("Daily Return (%)")
    axes[1, 1].set_ylabel("Density")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(MARKET_RESULTS_DIR / "returns_analysis.png", dpi=150)
    print(f"Saved: {MARKET_RESULTS_DIR / 'returns_analysis.png'}")
    plt.show()


def plot_rolling_metrics(df: pd.DataFrame):
    """Plot rolling Alpha and relative strength"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Plot 1: Rolling Alpha
    rolling_alpha = calculate_alpha(df, window=252)
    axes[0].plot(df.index, rolling_alpha * 100, color="green", linewidth=1)
    axes[0].axhline(y=0, color="black", linestyle="--")
    axes[0].fill_between(df.index, 0, rolling_alpha * 100, where=(rolling_alpha > 0), 
                         color="green", alpha=0.3, label="Positive Alpha (Outperforming)")
    axes[0].fill_between(df.index, 0, rolling_alpha * 100, where=(rolling_alpha < 0), 
                         color="red", alpha=0.3, label="Negative Alpha (Underperforming)")
    axes[0].set_title("252-Day Rolling Alpha (Risk-Adjusted Outperformance)", fontsize=14)
    axes[0].set_ylabel("Alpha (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: 20-day Relative Strength
    rs = calculate_relative_strength(df, window=20)
    axes[1].plot(df.index, rs, color="blue", linewidth=1)
    axes[1].axhline(y=1, color="black", linestyle="--")
    axes[1].fill_between(df.index, 1, rs, where=(rs > 1), 
                         color="green", alpha=0.3, label="AAPL Stronger")
    axes[1].fill_between(df.index, 1, rs, where=(rs < 1), 
                         color="red", alpha=0.3, label="S&P 500 Stronger")
    axes[1].set_title("20-Day Relative Strength (AAPL vs S&P 500)", fontsize=14)
    axes[1].set_ylabel("Relative Strength")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(MARKET_RESULTS_DIR / "rolling_metrics.png", dpi=150)
    print(f"Saved: {MARKET_RESULTS_DIR / 'rolling_metrics.png'}")
    plt.show()


def generate_market_report(df: pd.DataFrame, period_analysis: pd.DataFrame):
    """Generate comprehensive market comparison report"""
    print("\n" + "="*70)
    print("MARKET COMPARISON REPORT: APPLE vs S&P 500")
    print("="*70)
    
    # Overall statistics
    total_return_aapl = (df["AAPL"].iloc[-1] / df["AAPL"].iloc[0] - 1) * 100
    total_return_sp500 = (df["SP500"].iloc[-1] / df["SP500"].iloc[0] - 1) * 100
    
    print(f"\n📊 OVERALL PERFORMANCE ({df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')})")
    print("-"*70)
    print(f"  Apple (AAPL) Total Return:    {total_return_aapl:>10.2f}%")
    print(f"  S&P 500 Total Return:         {total_return_sp500:>10.2f}%")
    print(f"  AAPL Outperformance:          {total_return_aapl - total_return_sp500:>10.2f}%")
    
    # Calculate overall Beta
    overall_beta = df["AAPL_Return"].cov(df["SP500_Return"]) / df["SP500_Return"].var()
    overall_corr = df["AAPL_Return"].corr(df["SP500_Return"])
    
    print(f"\n📈 RISK METRICS")
    print("-"*70)
    print(f"  Overall Beta:                 {overall_beta:>10.2f}")
    print(f"  Overall Correlation:          {overall_corr:>10.3f}")
    print(f"  AAPL Volatility (Annual):     {df['AAPL_Return'].std() * np.sqrt(252) * 100:>10.2f}%")
    print(f"  S&P 500 Volatility (Annual):  {df['SP500_Return'].std() * np.sqrt(252) * 100:>10.2f}%")
    
    # Interpretation
    print(f"\n📝 INTERPRETATION")
    print("-"*70)
    if overall_beta > 1.2:
        print(f"  • AAPL is HIGHLY VOLATILE (β={overall_beta:.2f}): Moves ~{overall_beta:.1f}x the market")
    elif overall_beta > 1:
        print(f"  • AAPL is MORE VOLATILE than market (β={overall_beta:.2f})")
    elif overall_beta > 0.8:
        print(f"  • AAPL MOVES WITH the market (β={overall_beta:.2f})")
    else:
        print(f"  • AAPL is LESS VOLATILE than market (β={overall_beta:.2f})")
    
    if overall_corr > 0.7:
        print(f"  • STRONG CORRELATION ({overall_corr:.2f}): AAPL closely follows market trends")
    elif overall_corr > 0.4:
        print(f"  • MODERATE CORRELATION ({overall_corr:.2f}): AAPL partially follows market")
    else:
        print(f"  • WEAK CORRELATION ({overall_corr:.2f}): AAPL moves independently of market")
    
    if total_return_aapl > total_return_sp500 * 2:
        print(f"  • AAPL has SIGNIFICANTLY OUTPERFORMED the market by {total_return_aapl - total_return_sp500:.0f}%")
    elif total_return_aapl > total_return_sp500:
        print(f"  • AAPL has OUTPERFORMED the market by {total_return_aapl - total_return_sp500:.0f}%")
    else:
        print(f"  • AAPL has UNDERPERFORMED the market by {total_return_sp500 - total_return_aapl:.0f}%")
    
    # Period analysis
    print(f"\n📅 PERFORMANCE BY PERIOD")
    print("-"*70)
    print(period_analysis.to_string(index=False))
    
    # Save report
    report_path = MARKET_RESULTS_DIR / "market_comparison_report.txt"
    with open(report_path, "w") as f:
        f.write("MARKET COMPARISON REPORT: APPLE vs S&P 500\n")
        f.write("="*70 + "\n\n")
        f.write(f"Period: {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}\n\n")
        f.write("OVERALL PERFORMANCE\n")
        f.write(f"AAPL Total Return: {total_return_aapl:.2f}%\n")
        f.write(f"S&P 500 Total Return: {total_return_sp500:.2f}%\n")
        f.write(f"Outperformance: {total_return_aapl - total_return_sp500:.2f}%\n\n")
        f.write("RISK METRICS\n")
        f.write(f"Beta: {overall_beta:.2f}\n")
        f.write(f"Correlation: {overall_corr:.3f}\n\n")
        f.write("PERIOD ANALYSIS\n")
        f.write(period_analysis.to_string(index=False))
    
    print(f"\nReport saved to: {report_path}")
    
    # Save period analysis to CSV
    period_analysis.to_csv(MARKET_RESULTS_DIR / "period_analysis.csv", index=False)
    print(f"Period analysis saved to: {MARKET_RESULTS_DIR / 'period_analysis.csv'}")
    
    return {
        "total_return_aapl": total_return_aapl,
        "total_return_sp500": total_return_sp500,
        "outperformance": total_return_aapl - total_return_sp500,
        "beta": overall_beta,
        "correlation": overall_corr
    }


def add_market_features_to_dataset(df: pd.DataFrame):
    """
    Create enhanced dataset with S&P 500 features for ML models
    This can help models understand market context
    """
    print("\n" + "="*70)
    print("ADDING MARKET FEATURES TO DATASET")
    print("="*70)
    
    # Calculate market features
    df["Market_Return"] = df["SP500_Return"]
    df["Market_Volatility"] = df["SP500_Return"].rolling(10).std()
    df["AAPL_vs_Market"] = df["AAPL_Return"] - df["SP500_Return"]  # Excess return
    df["Rolling_Beta"] = calculate_beta(df, window=60)
    df["Rolling_Correlation"] = calculate_correlation(df, window=60)
    df["Relative_Strength"] = calculate_relative_strength(df, window=20)
    
    # Market trend indicator
    df["Market_Trend"] = np.where(df["SP500"].rolling(20).mean() > df["SP500"].rolling(50).mean(), 1, -1)
    
    # Save enhanced dataset
    enhanced_df = df.dropna()
    enhanced_path = MARKET_RESULTS_DIR / "aapl_with_market_features.csv"
    enhanced_df.to_csv(enhanced_path)
    
    print(f"\nNew market features added:")
    print(f"  • Market_Return: S&P 500 daily return")
    print(f"  • Market_Volatility: 10-day rolling volatility of S&P 500")
    print(f"  • AAPL_vs_Market: AAPL excess return over market")
    print(f"  • Rolling_Beta: 60-day rolling beta")
    print(f"  • Rolling_Correlation: 60-day correlation with market")
    print(f"  • Relative_Strength: 20-day relative strength vs market")
    print(f"  • Market_Trend: Bull (1) or Bear (-1) based on moving averages")
    print(f"\nEnhanced dataset saved to: {enhanced_path}")
    print(f"Shape: {enhanced_df.shape}")
    
    return enhanced_df


def run_market_analysis():
    """Run complete market comparison analysis"""
    print("="*70)
    print("APPLE vs S&P 500 MARKET COMPARISON ANALYSIS")
    print("="*70)
    
    # Download data
    df = download_market_data(start_date="2010-01-01")
    
    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_price_comparison(df)
    plot_returns_analysis(df)
    plot_rolling_metrics(df)
    
    # Analyze by period
    print("\n📅 Analyzing by period...")
    period_analysis = analyze_by_period(df)
    
    # Generate report
    summary = generate_market_report(df, period_analysis)
    
    # Add market features for ML
    enhanced_df = add_market_features_to_dataset(df)
    
    print("\n" + "="*70)
    print("MARKET ANALYSIS COMPLETE!")
    print(f"Results saved to: {MARKET_RESULTS_DIR}")
    print("="*70)
    
    return df, period_analysis, summary


if __name__ == "__main__":
    df, period_analysis, summary = run_market_analysis()
