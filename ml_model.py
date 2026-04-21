import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import os
from utils import fetch_ohlcv, add_indicators
from binance.client import Client
from config import SYMBOLS

MODEL_FILE = 'models/trading_model.joblib'
DATA_FILE = 'data/historic_data.csv'

def prepare_data(df):
    df = add_indicators(df)
    if len(df) < 50:
        return None, None
    
    # === IMPROVED LABELING ===
    df['future_return'] = df['close'].shift(-1) / df['close'] - 1
    
    # Much more realistic threshold (0.1% instead of 0.5%)
    threshold = 0.0010  
    
    df['label'] = 0
    df.loc[df['future_return'] > threshold, 'label'] = 1
    df.loc[df['future_return'] < -threshold, 'label'] = -1
    
    features = ['rsi', 'macd', 'bb_upper', 'bb_middle', 'bb_lower', 'atr', 'returns']
    X = df[features].dropna()
    y = df['label'].loc[X.index]
    
    print(f"Label distribution: {y.value_counts().to_dict()}")
    
    return X, y


def train_model():
    print("🔄 Training new ML model with improved labeling...")
    client = Client('', '')
    
    all_data = []
    for symbol in SYMBOLS:
        try:
            df = fetch_ohlcv(client, symbol, '5m', limit=1200)  # More data
            df['symbol'] = symbol
            all_data.append(df)
            print(f"✅ Loaded {len(df)} candles for {symbol}")
        except Exception as e:
            print(f"❌ Failed to load {symbol}: {e}")
    
    if not all_data:
        print("❌ No data could be loaded!")
        return None
    
    df_total = pd.concat(all_data, ignore_index=True)
    df_total.to_csv(DATA_FILE, index=False)
    
    X, y = prepare_data(df_total)
    if X is None or len(X) < 200:
        print("❌ Not enough data to train model.")
        return None
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    
    # Improved model
    model = RandomForestClassifier(
        n_estimators=300, 
        max_depth=12, 
        random_state=42,
        class_weight='balanced',      # Very important for imbalanced labels
        min_samples_leaf=2
    )
    model.fit(X_train, y_train)
    
    accuracy = model.score(X_test, y_test)
    print(f"✅ Model trained successfully! Test accuracy: {accuracy:.2%}")
    print(f"Label distribution in training: {y_train.value_counts().to_dict()}")
    
    joblib.dump(model, MODEL_FILE)
    return model


def load_model():
    if os.path.exists(MODEL_FILE):
        try:
            model = joblib.load(MODEL_FILE)
            print("✅ Model loaded successfully")
            return model
        except:
            print("⚠️ Could not load model")
            return None
    return None


def predict_signal(model, df):
    if model is None or len(df) < 30:
        return 0, 0.0
    
    try:
        df = add_indicators(df)
        if len(df) == 0:
            return 0, 0.0
            
        features = ['rsi', 'macd', 'bb_upper', 'bb_middle', 'bb_lower', 'atr', 'returns']
        X = df[features].iloc[-1:].copy()
        
        prob = model.predict_proba(X)[0]
        pred = model.predict(X)[0]
        confidence = float(max(prob))
        
        return int(pred), confidence
    except Exception as e:
        print(f"⚠️ Predict error: {e}")
        return 0, 0.0