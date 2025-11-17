import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

df = pd.read_csv("extraction/aapl_features_dataset.csv", skiprows=[1])
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# Calculate key metrics
initial_price = df['Close'].iloc[0]
final_price = df['Close'].iloc[-1]
total_return = ((final_price - initial_price) / initial_price) * 100
avg_daily_return = df['Daily_Return'].mean() * 100
std_daily_return = df['Daily_Return'].std() * 100
positive_days = (df['Daily_Return'] > 0).sum()

avg_rsi = df['RSI_14'].mean()
overbought_days = (df['RSI_14'] > 70).sum()
oversold_days = (df['RSI_14'] < 30).sum()

holiday_returns = df[df['Is_Holiday_Season'] == 1]['Daily_Return'].mean() * 100
non_holiday_returns = df[df['Is_Holiday_Season'] == 0]['Daily_Return'].mean() * 100
january_returns = df[df['Is_January_Effect'] == 1]['Daily_Return'].mean() * 100
other_months_returns = df[df['Is_January_Effect'] == 0]['Daily_Return'].mean() * 100

print(f"\nDataset: {len(df)} trading days ({df['Date'].min().date()} to {df['Date'].max().date()})")
print(f"Total return: {total_return:.1f}% (${initial_price:.2f} → ${final_price:.2f})")
print(f"Avg daily return: {avg_daily_return:.3f}% ± {std_daily_return:.2f}%")
print(f"Win rate: {positive_days/len(df)*100:.1f}% ({positive_days}/{len(df)} days)")
print(f"RSI: {avg_rsi:.1f} avg, {overbought_days} overbought, {oversold_days} oversold")
print(f"Seasonal: Holiday {holiday_returns:.3f}% vs Regular {non_holiday_returns:.3f}%")
print(f"          January {january_returns:.3f}% vs Others {other_months_returns:.3f}%")
print("\nGenerating plots...")

# Price evolution
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df['Date'], df['Close'], linewidth=1.5, color='#2E86AB', label='Close Price')
ax.fill_between(df['Date'], df['Close'], alpha=0.3, color='#2E86AB')
ax.set_title('Apple Stock Price Evolution (2010-2024)', fontsize=16, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price ($)', fontsize=12)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig('docs/1_price_evolution.png', dpi=300, bbox_inches='tight')
plt.close()

# Returns distribution
fig, ax = plt.subplots(figsize=(12, 6))
ax.hist(df['Daily_Return'] * 100, bins=100, color='#A23B72', alpha=0.7, edgecolor='black')
ax.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Return')
ax.axvline(x=avg_daily_return, color='green', linestyle='--', linewidth=2,
           label=f'Mean: {avg_daily_return:.3f}%')
ax.set_title('Distribution of Daily Returns', fontsize=16, fontweight='bold')
ax.set_xlabel('Daily Return (%)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/2_returns_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# Price and RSI
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax1.plot(df['Date'], df['Close'], linewidth=1.5, color='#2E86AB')
ax1.set_title('Apple Stock Price & RSI Indicator', fontsize=16, fontweight='bold')
ax1.set_ylabel('Price ($)', fontsize=12)
ax1.grid(True, alpha=0.3)

ax2.plot(df['Date'], df['RSI_14'], linewidth=1.5, color='#F18F01')
ax2.axhline(y=70, color='red', linestyle='--', linewidth=1, label='Overbought (70)')
ax2.axhline(y=30, color='green', linestyle='--', linewidth=1, label='Oversold (30)')
ax2.fill_between(df['Date'], 30, 70, alpha=0.1, color='gray')
ax2.set_ylabel('RSI', fontsize=12)
ax2.set_xlabel('Date', fontsize=12)
ax2.legend(loc='upper left')
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 100)
plt.tight_layout()
plt.savefig('docs/3_price_and_rsi.png', dpi=300, bbox_inches='tight')
plt.close()

# Volatility
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df['Date'], df['Volatility_10'] * 100, linewidth=1.5, color='#C73E1D')
ax.fill_between(df['Date'], df['Volatility_10'] * 100, alpha=0.3, color='#C73E1D')
ax.set_title('10-Day Rolling Volatility', fontsize=16, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Volatility (%)', fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/4_volatility.png', dpi=300, bbox_inches='tight')
plt.close()

# Seasonal effects
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(2)
width = 0.35
ax.bar(x - width/2, [holiday_returns, january_returns], width,
       label='Special Period', color='#06A77D')
ax.bar(x + width/2, [non_holiday_returns, other_months_returns], width,
       label='Regular Period', color='#D4A5A5')
ax.set_title('Seasonal Effects on Returns', fontsize=16, fontweight='bold')
ax.set_ylabel('Average Daily Return (%)', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(['Holiday Season\nvs Rest', 'January\nvs Other Months'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.tight_layout()
plt.savefig('docs/5_seasonal_effects.png', dpi=300, bbox_inches='tight')
plt.close()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
cols = ['Close', 'Volume', 'Daily_Return', 'Volatility_10', 'RSI_14',
        'EMA_26', 'BB_percent', 'HL_Range']
corr = df[cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('docs/6_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# Price vs volume
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax1.plot(df['Date'], df['Close'], linewidth=1.5, color='#2E86AB')
ax1.set_title('Price vs Trading Volume', fontsize=16, fontweight='bold')
ax1.set_ylabel('Price ($)', fontsize=12)
ax1.grid(True, alpha=0.3)

ax2.bar(df['Date'], df['Volume'], width=1, color='#F18F01', alpha=0.6)
ax2.set_ylabel('Volume', fontsize=12)
ax2.set_xlabel('Date', fontsize=12)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/7_price_volume.png', dpi=300, bbox_inches='tight')
plt.close()

print("Done. 7 plots saved to docs/")

