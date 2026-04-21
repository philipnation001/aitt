from utils import send_telegram
from ml_model import train_model, load_model
from strategy import run_strategy
from config import RETRAIN_EVERY_HOURS
import time
import os

print("🚀 Starting AI Trading Bot...")
# send_telegram("🤖 AI Trading Bot Started! Learning mode ON.")

# Initial training
if not os.path.exists('models/trading_model.joblib'):
    print("No model found → Training first model...")
    train_model()

model = load_model()
last_retrain = time.time()

while True:
    try:
        run_strategy()
        
        # Self-learning (retrain)
        if time.time() - last_retrain > RETRAIN_EVERY_HOURS * 3600:
            print("🔄 Retraining model with latest data...")
            train_model()
            model = load_model()
            last_retrain = time.time()
            # send_telegram("📈 Model retrained! Becoming smarter.")
        
        time.sleep(300)   # 5 minutes
        
    except Exception as e:
        error_msg = f"⚠️ Critical Error: {str(e)}"
        print(error_msg)
        # send_telegram(error_msg)
        time.sleep(60)