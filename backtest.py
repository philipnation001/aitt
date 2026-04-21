from binance.client import Client
import pandas as pd
from ml_model import train_model
from utils import fetch_ohlcv
from config import SYMBOLS

def backtest():
    print("🚀 Starting backtest with learning simulation...\n")
    
    client = Client('', '')  # Public data only
    
    all_dfs = []
    for symbol in SYMBOLS:
        try:
            df = fetch_ohlcv(client, symbol, '5m', limit=1000)
            df['symbol'] = symbol  # Add symbol column to distinguish
            all_dfs.append(df)
            print(f"✅ Downloaded {len(df)} candles for {symbol}")
        except Exception as e:
            print(f"❌ Error downloading {symbol}: {e}")
    
    if not all_dfs:
        print("❌ No data downloaded!")
        return
    
    # Combine all data and fix index issue
    df = pd.concat(all_dfs, ignore_index=True)
    df = df.sort_values(['symbol', 'timestamp']).reset_index(drop=True)
    
    print(f"\nTotal candles loaded: {len(df)}")
    print(f"Symbols included: {df['symbol'].unique()}")
    
    # Train the model (this will also save it)
    train_model()
    
    print("\n✅ Backtest completed! Model is trained and saved.")

if __name__ == "__main__":
    backtest()