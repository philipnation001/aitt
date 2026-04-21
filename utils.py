import pandas as pd
import pandas_ta as ta
import feedparser
import requests
from binance.client import Client
from datetime import datetime

def get_binance_client():
    from config import API_KEY, API_SECRET
    return Client(API_KEY, API_SECRET)

def fetch_ohlcv(client, symbol, timeframe, limit=1000):
    klines = client.get_klines(symbol=symbol, interval=timeframe, limit=limit)
    df = pd.DataFrame(klines, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 
                                       'close_time', 'quote_asset_volume', 'number_of_trades', 
                                       'taker_buy_base', 'taker_buy_quote', 'ignore'])
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Convert only numeric columns to float
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    df[numeric_cols] = df[numeric_cols].astype(float)
    
    return df

def add_indicators(df):
    df = df.copy()
    df = df.reset_index(drop=True)
    
    # RSI
    df['rsi'] = ta.rsi(df['close'], length=14)
    
    # MACD
    macd_df = ta.macd(df['close'])
    df['macd'] = macd_df.iloc[:, 0]      # MACD line
    df['macd_signal'] = macd_df.iloc[:, 1]  # Signal line
    
    # Bollinger Bands - safer way (avoid column name issues)
    bb = ta.bbands(df['close'])
    df['bb_lower'] = bb.iloc[:, 0]   # Lower band
    df['bb_middle'] = bb.iloc[:, 1]  # Middle band
    df['bb_upper'] = bb.iloc[:, 2]   # Upper band
    
    # ATR
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    
    # Returns
    df['returns'] = df['close'].pct_change()
    
    return df.dropna()



def get_simple_news_sentiment(symbol):
    feed = feedparser.parse('https://www.coindesk.com/arc/outboundfeeds/rss/')
    sentiment = 0.0
    coin = symbol.replace('USDT', '').lower()
    for entry in feed.entries[:5]:
        title = entry.title.lower()
        if coin in title:
            if any(word in title for word in ['bull', 'rise', 'up', 'surge', 'rally']):
                sentiment += 0.3
            elif any(word in title for word in ['bear', 'drop', 'down', 'crash', 'fall']):
                sentiment -= 0.3
    return sentiment

def send_telegram(message):
    from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {'chat_id': TELEGRAM_CHAT_ID, 'text': message}
    try:
        requests.post(url, data=payload, timeout=10)
    except:
        pass