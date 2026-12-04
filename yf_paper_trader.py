import os
import time
import csv
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, time as dtime
import pytz

# Optional Telegram Alerts via GitHub Secrets
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Strategy Parameters (50% Supertrend Hold + Target/SL + EMA 9 Body Touch Exit)
ST_PERIOD = 10
ST_MULTIPLIER = 3.0
EMA_PERIOD = 9
TARGET_PCT = float(os.getenv("TARGET_PCT", "1.5"))
STOPLOSS_PCT = float(os.getenv("STOPLOSS_PCT", "0.5"))
QTY = 1

ENTRY_START = dtime(9, 15)
ENTRY_END = dtime(14, 0)
EXIT_TIME = dtime(15, 10)
STOP_BOT_TIME = dtime(15, 12)
IST = pytz.timezone("Asia/Kolkata")
LOG_FILE = "paper_trades.csv"

positions = {}


def load_symbols():
    """Load symbols from NSE live API, fallback to local fno_stocks.txt."""
    indices = ["^NSEI", "^NSEBANK", "^BSESN"]
    try:
        session = requests.Session()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }
        session.get("https://www.nseindia.com", headers=headers, timeout=10)
        url = "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O"
        r = session.get(url, headers=headers, timeout=10)
        if r.status_code == 200:
            data = r.json().get("data", [])
            fo = [
                f"{item['symbol']}.NS"
                for item in data
                if item.get("symbol") and item.get("priority", 0) == 0
            ]
            if len(fo) > 50:
                return indices + sorted(set(fo))
    except Exception as e:
        print(f"NSE API skipped ({e}), loading fno_stocks.txt", flush=True)

    if os.path.exists("fno_stocks.txt"):
        with open("fno_stocks.txt", "r") as f:
            return [line.strip() for line in f if line.strip()]
    return indices


def send_alert(msg: str):
    print(f"[{datetime.now(IST).strftime('%H:%M:%S')}] {msg}", flush=True)
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg}, timeout=5)
        except Exception as e:
            print(f"Telegram Error: {e}", flush=True)


def log_trade(symbol, side, entry_time, entry_price, exit_time, exit_price, reason):
    pnl = (exit_price - entry_price) * QTY if side == "CE" else (entry_price - exit_price) * QTY
    pnl_pct = ((exit_price - entry_price) / entry_price * 100) if side == "CE" else ((entry_price - exit_price) / entry_price * 100)
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Date", "Symbol", "Side", "Entry_Time", "Entry_Price", "Exit_Time", "Exit_Price", "Reason", "PnL", "PnL_%"])
        writer.writerow([
            datetime.now(IST).strftime("%Y-%m-%d"),
            symbol, side, entry_time, round(entry_price, 2),
            exit_time, round(exit_price, 2), reason, round(pnl, 2), round(pnl_pct, 2)
        ])


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 20:
        return pd.DataFrame()

    df["ema9"] = df["Close"].ewm(span=EMA_PERIOD, adjust=False).mean()
    high, low, close = df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)

    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = pd.Series(tr).ewm(alpha=1 / ST_PERIOD, adjust=False).mean().values
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + ST_MULTIPLIER * atr
    lower_basic = hl2 - ST_MULTIPLIER * atr

    upper, lower = np.zeros(n), np.zeros(n)
    st_dir = np.ones(n, dtype=int)
    upper[0], lower[0] = upper_basic[0], lower_basic[0]

    for i in range(1, n):
        upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
        lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        if st_dir[i - 1] == 1:
            st_dir[i] = -1 if close[i] < lower[i] else 1
        else:
            st_dir[i] = 1 if close[i] > upper[i] else -1

    df["st_dir"] = st_dir
    return df


def evaluate_symbol(symbol: str, df: pd.DataFrame):
    df = compute_indicators(df)
    if df.empty or len(df) < 4:
        return

    now_ist = datetime.now(IST)
    now_time = now_ist.time()
    c_prev_flip, c_flip, c_hold, c_curr = df.iloc[-4], df.iloc[-3], df.iloc[-2], df.iloc[-1]

    # --- EXIT CHECK ---
    if symbol in positions:
        pos = positions[symbol]
        side = pos["side"]
        exit_reason, exit_price = None, None

        if now_time >= EXIT_TIME:
            exit_reason, exit_price = "15:10 SESSION EXIT", float(c_curr["Close"])
        elif side == "CE":
            if c_curr["Low"] <= pos["sl"]:
                exit_reason, exit_price = "STOP LOSS", pos["sl"]
            elif c_curr["High"] >= pos["target"]:
                exit_reason, exit_price = "TARGET", pos["target"]
        elif side == "PE":
            if c_curr["High"] >= pos["sl"]:
                exit_reason, exit_price = "STOP LOSS", pos["sl"]
            elif c_curr["Low"] <= pos["target"]:
                exit_reason, exit_price = "TARGET", pos["target"]

        if not exit_reason:
            body_low = min(c_hold["Open"], c_hold["Close"])
            body_high = max(c_hold["Open"], c_hold["Close"])
            if body_low <= c_hold["ema9"] <= body_high:
                exit_reason, exit_price = "EMA 9 BODY TOUCH", float(c_curr["Open"])

        if exit_reason:
            log_trade(symbol, side, pos["time"], pos["entry"], now_ist.strftime("%H:%M:%S"), exit_price, exit_reason)
            send_alert(f"🔴 EXIT {side} | {symbol} @ {exit_price:.2f} | Reason: {exit_reason}")
            del positions[symbol]
        return

    # --- 50% HOLD ENTRY CHECK (09:15 to 14:00 IST) ---
    if not (ENTRY_START <= now_time <= ENTRY_END):
        return

    midpoint = (c_flip["High"] + c_flip["Low"]) / 2.0

    if c_prev_flip["st_dir"] == -1 and c_flip["st_dir"] == 1 and c_hold["Low"] >= midpoint:
        entry_price = float(c_curr["Open"])
        positions[symbol] = {
            "side": "CE", "entry": entry_price, "time": now_ist.strftime("%H:%M:%S"),
            "target": entry_price * (1 + TARGET_PCT / 100.0),
            "sl": entry_price * (1 - STOPLOSS_PCT / 100.0),
        }
        send_alert(f"🟢 PAPER BUY CE | {symbol} @ {entry_price:.2f} | TGT: {positions[symbol]['target']:.2f} | SL: {positions[symbol]['sl']:.2f}")

    elif c_prev_flip["st_dir"] == 1 and c_flip["st_dir"] == -1 and c_hold["High"] <= midpoint:
        entry_price = float(c_curr["Open"])
        positions[symbol] = {
            "side": "PE", "entry": entry_price, "time": now_ist.strftime("%H:%M:%S"),
            "target": entry_price * (1 - TARGET_PCT / 100.0),
            "sl": entry_price * (1 + STOPLOSS_PCT / 100.0),
        }
        send_alert(f"🟢 PAPER BUY PE | {symbol} @ {entry_price:.2f} | TGT: {positions[symbol]['target']:.2f} | SL: {positions[symbol]['sl']:.2f}")


def run_bot():
    symbols = load_symbols()
    send_alert(f"🚀 Live Paper Trader Started! Scanning {len(symbols)} F&O symbols + indices.")

    while True:
        now = datetime.now(IST)
        if now.time() >= STOP_BOT_TIME:
            send_alert("🏁 Market Closed. Paper Trader Stopped for the day.")
            break

        if now.time() >= ENTRY_START:
            for i in range(0, len(symbols), 50):
                batch = symbols[i:i + 50]
                try:
                    data = yf.download(batch, period="5d", interval="5m", group_by="ticker", progress=False, threads=True)
                    for sym in batch:
                        if sym in data and not data[sym].empty:
                            evaluate_symbol(sym, data[sym])
                except Exception as e:
                    print(f"Batch error: {e}", flush=True)
            time.sleep(60)
        else:
            time.sleep(20)


if __name__ == "__main__":
    run_bot()
