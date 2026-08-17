import pandas as pd
import numpy as np

def simulate_bitcoin_price(days=60, start_price=60000, mu=0.05, sigma=0.8):
    # Annualized mu and sigma to daily
    dt = 1/365
    np.random.seed(42) # For reproducibility

    prices = [start_price]
    for _ in range(1, days):
        z = np.random.normal()
        # Geometric Brownian Motion
        price = prices[-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)
        prices.append(price)

    dates = pd.date_range(start='2023-01-01', periods=days)
    df = pd.DataFrame({'Date': dates, 'Price': prices})
    df.set_index('Date', inplace=True)
    return df

def apply_golden_cross(df):
    df['SMA_7'] = df['Price'].rolling(window=7).mean()
    df['SMA_30'] = df['Price'].rolling(window=30).mean()

    df['Signal'] = 0  # 1 for buy, -1 for sell, 0 for hold
    df['Position'] = 0 # 1 if holding BTC, 0 if holding USD

    position = 0

    for i in range(1, len(df)):
        if pd.isna(df['SMA_30'].iloc[i]) or pd.isna(df['SMA_30'].iloc[i-1]):
            df.iloc[i, df.columns.get_loc('Position')] = position
            continue

        # Golden Cross: SMA_7 crosses above SMA_30
        if df['SMA_7'].iloc[i] > df['SMA_30'].iloc[i] and df['SMA_7'].iloc[i-1] <= df['SMA_30'].iloc[i-1]:
            if position == 0:
                df.iloc[i, df.columns.get_loc('Signal')] = 1
                position = 1
        # Death Cross: SMA_7 crosses below SMA_30
        elif df['SMA_7'].iloc[i] < df['SMA_30'].iloc[i] and df['SMA_7'].iloc[i-1] >= df['SMA_30'].iloc[i-1]:
            if position == 1:
                df.iloc[i, df.columns.get_loc('Signal')] = -1
                position = 0

        df.iloc[i, df.columns.get_loc('Position')] = position

    return df

def run_backtest(df, initial_capital=100000):
    capital = initial_capital
    btc_held = 0.0

    print("=== Daily Ledger of Trades ===")

    for i in range(len(df)):
        date = df.index[i].strftime('%Y-%m-%d')
        price = df['Price'].iloc[i]
        signal = df['Signal'].iloc[i]

        if signal == 1:
            btc_held = capital / price
            print(f"[{date}] BUY  | Price: ${price:,.2f} | Amount: {btc_held:.6f} BTC | Cost: ${capital:,.2f}")
            capital = 0.0
        elif signal == -1:
            capital = btc_held * price
            print(f"[{date}] SELL | Price: ${price:,.2f} | Amount: {btc_held:.6f} BTC | Value: ${capital:,.2f}")
            btc_held = 0.0

    # Final portfolio value
    final_value = capital + (btc_held * df['Price'].iloc[-1])
    print("\n=== Final Portfolio Performance ===")
    print(f"Initial Capital : ${initial_capital:,.2f}")
    print(f"Final Value     : ${final_value:,.2f}")
    print(f"Return          : {((final_value - initial_capital) / initial_capital) * 100:.2f}%")

if __name__ == "__main__":
    df = simulate_bitcoin_price(days=60)
    df = apply_golden_cross(df)
    run_backtest(df)
