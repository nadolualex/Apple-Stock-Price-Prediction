# Implementation Notes

## Project Overview

This project aims to predict Apple stock prices using machine learning techniques. We chose Apple because it's one of the most actively traded stocks with abundant historical data, making it ideal for time-series analysis and prediction tasks.

## Data Extraction

### Source and Method

We used the Yahoo Finance API through the `yfinance` Python library to extract historical stock data. This approach was chosen for several reasons:

- **Reliability**: Yahoo Finance provides clean, adjusted data that accounts for stock splits and dividends
- **Accessibility**: Free API with no rate limits for our use case
- **Completeness**: Offers 15+ years of daily trading data with consistent formatting

The extraction process is straightforward - we download OHLCV (Open, High, Low, Close, Volume) data from February 2010 to present, giving us nearly 4,000 trading days to work with.

### Data Quality

After extraction, we performed basic cleaning:
- Removed rows with missing values (primarily from rolling window calculations)
- Verified data consistency across the time series
- Confirmed proper date ordering
- We thought about getting rid of weekends and legal holidays but the Yahoo Finance API already takes care of that for us

The final dataset contains 3,974 observations with no gaps or anomalies.


## Why These 8 Features?

We didn't just want to predict prices based on raw OHLCV data. Professional traders use technical indicators to identify patterns and trends, so we engineered 8 additional features that capture different aspects of market behavior.

#### 1. Daily Return
**What it is**: Percentage change in closing price from one day to the next.

**Why we chose it**: This is the most fundamental metric in finance. It normalizes price movements and makes them comparable across different time periods. Our analysis shows an average daily return of 0.113%, which compounds to roughly 29% annually - impressive but realistic for a growth stock like Apple.

#### 2. Volatility (10-day)
**What it is**: Rolling standard deviation of daily returns over a 10-day window.

**Why we chose it**: Volatility measures risk and uncertainty. We noticed that volatility spikes during market crises (COVID-19 in March 2020, tech selloff in 2022) and tends to mean-revert. This pattern could help our model anticipate price swings. The 10-day window balances responsiveness with stability.

#### 3. RSI (Relative Strength Index, 14-day)
**What it is**: Momentum oscillator that measures the speed and magnitude of price changes, scaled 0-100.

**Why we chose it**: RSI is widely used to identify overbought (>70) and oversold (<30) conditions. In our data, we found that 23% of days show overbought conditions while only 8% show oversold - suggesting Apple tends to be in high demand. The 14-day period is the standard in technical analysis.

#### 4. EMA (Exponential Moving Average, 26-day)
**What it is**: Weighted average that gives more importance to recent prices.

**Why we chose it**: EMAs smooth out price noise and reveal underlying trends. The 26-day period is commonly used in MACD calculations and provides a good medium-term trend indicator. We observed very high correlation (0.99+) with closing price, which makes sense - it's essentially a smoothed version of the price itself.

#### 5. Bollinger Bands Percentage
**What it is**: Position of the current price within the Bollinger Bands (20-day MA ± 2 standard deviations).

**Why we chose it**: This tells us whether the stock is trading near its upper band (potentially overbought) or lower band (potentially oversold) relative to recent volatility. A value of 0.5 means the price is at the middle band, while 1.0 means it's at the upper band.

#### 6. High-Low Range
**What it is**: Intraday volatility calculated as (High - Low) / Close.

**Why we chose it**: This captures how much the price fluctuates within a single trading day, independent of the closing price. Days with large ranges often indicate uncertainty or significant news events. Average HL range is about 2%, but it can spike to 20%+ during major announcements.

#### 7. Holiday Season Indicator
**What it is**: Binary flag for November 15 - December 31.

**Why we chose it**: We wanted to test the "Santa Rally" hypothesis - the idea that stocks perform better during the holiday season. Surprisingly, our data shows the opposite: Apple returns 0.086% during holidays vs 0.116% during regular periods. This was unexpected and suggests that seasonal effects might not apply to tech stocks the same way they do to the broader market.

#### 8. January Effect Indicator
**What it is**: Binary flag for the month of January.

**Why we chose it**: The January Effect is a well-known market anomaly where stocks supposedly outperform in January. Again, we found the opposite in Apple's case: 0.024% in January vs 0.120% in other months. This could be due to tax-loss harvesting or profit-taking after year-end rallies.

### Feature Selection Rationale

We had 8 features to avoid overfitting that capture different aspects:
- **Momentum**: Daily Return, RSI
- **Volatility**: Volatility_10, HL_Range, BB_percent
- **Trend**: EMA_26
- **Seasonality**: Holiday Season, January Effect

This gives our future models diverse information without redundancy (though we know that EMA and Close are highly correlated).

## Key Observations

### 1. Exceptional Long-Term Performance
The stock grew from $5.84 to $272.41 over 15 years - a 4,564% return. This isn't just luck; it reflects Apple's transformation from a computer company to a consumer electronics and services giant. The growth wasn't linear though as we saw distinct phases corresponding to product launches (iPhone, iPad, Apple Watch) and market cycles.

### 2. Volatility Clustering
We observed that high volatility periods cluster together. When the market gets nervous, it stays nervous for a while. This is visible in our volatility plot around March 2020 (COVID) and throughout 2022 (inflation fears, tech selloff). This suggests that volatility itself might be predictable.

### 3. RSI as a Contrarian Indicator
While RSI is meant to signal overbought/oversold conditions, we noticed that Apple can stay "overbought" (RSI > 70) for extended periods during bull runs. This suggests that for momentum stocks like Apple, traditional RSI thresholds might need adjustment.

### 4. Weak Seasonal Effects
This was our most surprising finding. Both the holiday season and January effect showed weaker-than-expected or even negative performance. This challenges conventional market wisdom and suggests that:
- Apple might be subject to profit-taking at year-end
- Institutional investors might rebalance portfolios in January
- Tech stocks might not follow the same seasonal patterns as the broader market

### 5. Volume Doesn't Predict Returns
Our correlation analysis shows that trading volume has weak correlation with next-day returns. High volume days can go either up or down. However, volume spikes often coincide with major price movements, suggesting it might be useful for volatility prediction rather than direction prediction.

## Implementation Details

### Technology Stack
- **Python 3.x**: Main programming language
- **pandas**: Data manipulation and analysis
- **yfinance**: Data extraction
- **matplotlib/seaborn**: Visualization
- **numpy**: Numerical computations

## Next Steps

### 1. Model Development
We plan to implement and compare several models:

**LSTM (Long Short-Term Memory)**
- Best suited for sequential data like stock prices
- Can capture long-term dependencies
- Requires careful tuning to avoid overfitting

**Random Forest**
- Ensemble method that handles non-linear relationships well
- Provides feature importance rankings
- Less prone to overfitting than single decision trees

**XGBoost**
- State-of-the-art gradient boosting
- Often wins Kaggle competitions
- Good at handling tabular data with mixed feature types

**Linear Regression (Baseline)**
- Simple benchmark to beat
- Helps us understand if complexity is actually helping

### 2. Evaluation Strategy
We'll use walk-forward validation rather than random train/test split. Our plan:
- Train on 2010-2022
- Validate on 2023
- Test on 2024 and 2025

Metrics we'll track:
- **RMSE/MAE**: How far off are our predictions?
- **Directional Accuracy**: What percentage of up/down movements does the model predict correctly?
- **Sharpe Ratio**: If we traded based on predictions, what would our risk-adjusted returns be?

### 4. Potential Challenges
We're aware of several issues:

**Overfitting**: With 8 features and 4,000 samples, we have enough data, but complex models like LSTM can still overfit. 

**Non-stationarity**: Stock prices aren't stationary and their statistical properties change over time. We might need to use differenced returns or apply transformations.

**Black Swan Events**: Our models will struggle with unprecedented events (COVID, financial crises). No amount of historical data can predict the truly unexpected.

**Look-ahead Bias**: We need to be careful not to use future information when making predictions. All features must be calculable using only past data.
