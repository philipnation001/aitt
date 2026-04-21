from utils import get_binance_client, fetch_ohlcv, get_simple_news_sentiment, send_telegram
from ml_model import load_model, predict_signal
from config import SYMBOLS, INVEST_PERCENT, STOP_LOSS_PCT, TAKE_PROFIT_PCT, MIN_CONFIDENCE, MIN_TRADE_AMOUNT
import time

client = get_binance_client()
model = load_model()

# Track entry prices for proper SL/TP
position_entry = {}   # symbol -> entry_price

def get_usdt_balance():
    try:
        account = client.get_account()
        for balance in account['balances']:
            if balance['asset'] == 'USDT':
                free = float(balance['free'])
                print(f"💰 USDT Free: ${free:.2f}")
                return free
        return 0.0
    except Exception as e:
        print(f"Error getting USDT balance: {e}")
        return 0.0


def get_coin_balance(symbol):
    try:
        coin = symbol.replace('USDT', '')
        account = client.get_account()
        for balance in account['balances']:
            if balance['asset'] == coin:
                return float(balance['free'])
        return 0.0
    except:
        return 0.0


def run_strategy():
    global model
    if model is None:
        print("⚠️ Model not loaded")
        return

    usdt_balance = get_usdt_balance()
    print(f"💰 Available USDT: ${usdt_balance:.2f}")

    for symbol in SYMBOLS:
        try:
            df = fetch_ohlcv(client, symbol, '5m', limit=100)
            if len(df) < 30:
                continue

            current_price = float(df['close'].iloc[-1])
            coin_balance = get_coin_balance(symbol)

            signal, confidence = predict_signal(model, df)
            news_sent = get_simple_news_sentiment(symbol)

            print(f"{symbol} | Price: {current_price:.4f} | Signal: {signal} | Conf: {confidence:.1%} | Holding: {coin_balance:.6f}")

            # ==================== BUY LOGIC ====================
            if (signal == 1 and confidence >= MIN_CONFIDENCE and usdt_balance >= MIN_TRADE_AMOUNT):

                invest_amount = usdt_balance * INVEST_PERCENT
                invest_amount = min(invest_amount, usdt_balance * 0.95)

                print(f"🚀 Attempting BUY {symbol} with ${invest_amount:.2f}")

                order = client.order_market_buy(
                    symbol=symbol,
                    quoteOrderQty=round(invest_amount, 2)
                )

                # Record entry price
                position_entry[symbol] = current_price

                send_telegram(f"🚀 **BUY EXECUTED**\n"
                              f"Pair: {symbol}\n"
                              f"Price: {current_price:.4f}\n"
                              f"Amount: ${invest_amount:.2f}\n"
                              f"Confidence: {confidence:.1%}")

            # ==================== SELL LOGIC ====================
            elif coin_balance > 0.000001 and symbol in position_entry:
                entry_price = position_entry[symbol]
                
                reason = ""
                if signal == -1 and confidence >= MIN_CONFIDENCE:
                    reason = "AI Sell Signal"
                elif current_price <= entry_price * (1 - STOP_LOSS_PCT):
                    reason = "Stop Loss Hit"
                elif current_price >= entry_price * (1 + TAKE_PROFIT_PCT):
                    reason = "Take Profit Hit"

                if reason:
                    sell_qty = round(coin_balance * 0.98, 6)
                    if sell_qty > 0:
                        order = client.order_market_sell(
                            symbol=symbol,
                            quantity=sell_qty
                        )
                        
                        pnl = ((current_price - entry_price) / entry_price) * 100
                        
                        send_telegram(f"🔴 **SELL EXECUTED**\n"
                                      f"Pair: {symbol}\n"
                                      f"Price: {current_price:.4f}\n"
                                      f"Reason: {reason}\n"
                                      f"PnL: {pnl:.2f}%")
                        
                        print(f"✅ SELL {symbol} - {reason} | PnL: {pnl:.2f}%")
                        position_entry.pop(symbol, None)

        except Exception as e:
            print(f"❌ Error trading {symbol}: {e}")

    print("--- Strategy cycle completed ---\n")