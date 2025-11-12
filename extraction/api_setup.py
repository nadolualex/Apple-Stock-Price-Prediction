import yfinance as yf
def get_ticker(symbol):
    return yf.Ticker(symbol)


def download_data(symbol, start_date=None, end_date=None, interval='1d'):
    return yf.download(symbol, start=start_date, end=end_date, interval=interval)


if __name__ == "__main__":
    # Example
    print("Yahoo Finance API is ready to use!")
    print("\nExample: Fetching Apple (AAPL) ticker info...")
    
    apple = get_ticker("AAPL")
    today_data = download_data("AAPL", interval='1d')
    print(f"Company: {apple.info.get('longName', 'N/A')}")
    print(f"Today's Close Price: {today_data['Close'].iloc[-1]}")

