import yfinance as yf
import pandas as pd

def get_ticker(symbol: str):
    return yf.Ticker(symbol)


def download_data(symbol: str, start_date=None, end_date=None, interval: str = "1d"):
    #Descarcă date istorice de preț pentru un simbol dat
    return yf.download(symbol, start=start_date, end=end_date, interval=interval)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Avem deja coloanele:
        Open, High, Low, Close, Volume
    și adaugam in plus inca 8 coloane noi:
        Daily_Return, Volatility_10, RSI_14,
        EMA_26, BB_percent, HL_Range,
        Is_Holiday_Season, Is_January_Effect
    """

    # Daily_Return (randament zilnic procentual)
    df["Daily_Return"] = df["Close"].pct_change()

    # Volatility_10 (deviația standard a Daily_Return pe 10 zile)
    df["Volatility_10"] = df["Daily_Return"].rolling(window=10).std()

    # HL_Range = (High - Low) / Close (volatilitate intraday)
    df["HL_Range"] = (df["High"] - df["Low"]) / df["Close"]

    # EMA_26 (media mobilă exponențială pe 26 zile)
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()

    # RSI_14 (Relative Strength Index pe 14 zile)
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # BB_percent (Bollinger Bands %B pe 20 zile)
    ma20 = df["Close"].rolling(window=20).mean()
    std20 = df["Close"].rolling(window=20).std()

    upper_band = ma20 + 2 * std20
    lower_band = ma20 - 2 * std20

    df["BB_percent"] = (df["Close"] - lower_band) / (upper_band - lower_band)

    # 7) Is_Holiday_Season: 15 noiembrie – 31 decembrie
    idx = df.index
    df["Is_Holiday_Season"] = (
        ((idx.month == 11) & (idx.day >= 15)) | (idx.month == 12)
    ).astype(int)

    # luna ianuarie
    df["Is_January_Effect"] = (idx.month == 1).astype(int)

    return df


if __name__ == "__main__":
    print("Yahoo Finance stock dataset builder")

    symbol = "AAPL"
    start_date = "2010-01-01"
    end_date = None  # până azi

    df = download_data(symbol, start_date=start_date, end_date=end_date, interval="1d")
    print("Shape raw:", df.shape)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    df.index.name = "Date"

    df = add_features(df)
    df = df.dropna()
    df = df.reset_index()

    ordered_cols = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Daily_Return",
        "Volatility_10",
        "RSI_14",
        "EMA_26",
        "BB_percent",
        "HL_Range",
        "Is_Holiday_Season",
        "Is_January_Effect",
    ]
    df = df[ordered_cols]

    # salvam intr un csv
    output_file = "aapl_features_dataset.csv"
    df.to_csv(output_file, index=False)

    print("Final shape:", df.shape)
    print(f"Saved clean -> {output_file}")
    print("Preview:")
    print(df.head())
