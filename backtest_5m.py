import os
import time
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta, time as dtime
import pytz

# ==========================================
# CONFIGURATION
# ==========================================
# DATA_SOURCE: "yahoo" (Max 60 days 5m - Free, No API key)
#              "dhan"  (Full 365 days / 1 year 5m - Needs DHAN_CLIENT_ID & DHAN_ACCESS_TOKEN)
DATA_SOURCE = os.getenv("DATA_SOURCE", "yahoo").lower()
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "365"))
TARGET_PCT = float(os.getenv("TARGET_PCT", "1.5"))      # e.g. 1.5 or 0.7
STOPLOSS_PCT = float(os.getenv("STOPLOSS_PCT", "0.5"))  # e.g. 0.5 or 0.4
COST_PCT = float(os.getenv("COST_PCT", "0.05"))         # Round-trip brokerage/slippage %

ST_PERIOD = 10
ST_MULTIPLIER = 3.0
EMA_PERIOD = 9
ENTRY_START = dtime(9, 15)
ENTRY_END = dtime(14, 0)
EXIT_TIME = dtime(15, 10)
IST = pytz.timezone("Asia/Kolkata")


def load_symbols():
    if os.path.exists("fno_stocks.txt"):
        with open("fno_stocks.txt", "r") as f:
            return [line.strip() for line in f if line.strip()]
    return ["^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS"]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 25:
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


def backtest_symbol(symbol: str, df: pd.DataFrame):
    df = compute_indicators(df)
    if df.empty or len(df) < 5:
        return []

    # Ensure timezone is IST
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)

    trades = []
    pos = None
    ema_exit_pending = False

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    ema9s = df["ema9"].values
    st_dirs = df["st_dir"].values
    times = df.index

    for i in range(3, len(df)):
        t = times[i]
        t_time = t.time()

        # --- MANAGE OPEN POSITION ---
        if pos is not None:
            side = pos["side"]
            exit_reason, exit_price = None, None

            # 1. Pending EMA 9 body touch exit from previous candle -> Exit at current Open
            if ema_exit_pending:
                exit_reason = "EMA 9 BODY TOUCH"
                exit_price = float(opens[i])
                ema_exit_pending = False

            # 2. Mandatory 15:10 IST Exit or new trading day gap
            elif t_time >= EXIT_TIME or t.date() != pos["entry_date"]:
                exit_reason = "15:10 SESSION EXIT"
                exit_price = float(opens[i]) if t.date() != pos["entry_date"] else float(closes[i])

            # 3. Intrabar Target / Stop-Loss Check (SL checked first conservatively)
            elif side == "CE":
                if lows[i] <= pos["sl"]:
                    exit_reason, exit_price = "STOP LOSS", pos["sl"]
                elif highs[i] >= pos["target"]:
                    exit_reason, exit_price = "TARGET", pos["target"]
            elif side == "PE":
                if highs[i] >= pos["sl"]:
                    exit_reason, exit_price = "STOP LOSS", pos["sl"]
                elif lows[i] <= pos["target"]:
                    exit_reason, exit_price = "TARGET", pos["target"]

            if exit_reason:
                raw_pct = ((exit_price - pos["entry"]) / pos["entry"] * 100.0) if side == "CE" else ((pos["entry"] - exit_price) / pos["entry"] * 100.0)
                net_pct = raw_pct - COST_PCT
                trades.append({
                    "Date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "Symbol": symbol,
                    "Side": side,
                    "Entry_Time": pos["entry_time"],
                    "Entry_Price": round(pos["entry"], 2),
                    "Exit_Time": t.strftime("%H:%M"),
                    "Exit_Price": round(exit_price, 2),
                    "Exit_Reason": exit_reason,
                    "Gross_PnL_%": round(raw_pct, 4),
                    "Net_PnL_%": round(net_pct, 4),
                })
                pos = None
                ema_exit_pending = False
                continue

            # 4. Check if THIS completed candle's body touches EMA 9 -> exit on NEXT candle open
            body_low = min(opens[i], closes[i])
            body_high = max(opens[i], closes[i])
            if body_low <= ema9s[i] <= body_high:
                ema_exit_pending = True
            continue

        # --- CHECK NEW 50% HOLD ENTRY (09:15 to 14:00 IST) ---
        if not (ENTRY_START <= t_time <= ENTRY_END):
            continue

        # Ensure flip candle and hold candle belong to same day
        if times[i - 2].date() != t.date() or times[i - 1].date() != t.date():
            continue

        midpoint = (highs[i - 2] + lows[i - 2]) / 2.0

        # CE: Green flip on i-2, Hold Low >= midpoint on i-1, Entry on i Open
        if st_dirs[i - 3] == -1 and st_dirs[i - 2] == 1 and lows[i - 1] >= midpoint:
            entry_price = float(opens[i])
            pos = {
                "side": "CE",
                "entry": entry_price,
                "entry_date": t.date(),
                "entry_time": t.strftime("%H:%M"),
                "target": entry_price * (1 + TARGET_PCT / 100.0),
                "sl": entry_price * (1 - STOPLOSS_PCT / 100.0),
            }
            # Check if entry candle itself hits SL/Target or EMA 9 body touch
            if lows[i] <= pos["sl"] or highs[i] >= pos["target"]:
                exit_reason = "STOP LOSS" if lows[i] <= pos["sl"] else "TARGET"
                exit_price = pos["sl"] if exit_reason == "STOP LOSS" else pos["target"]
                raw_pct = (exit_price - entry_price) / entry_price * 100.0
                trades.append({
                    "Date": t.strftime("%Y-%m-%d"), "Symbol": symbol, "Side": "CE",
                    "Entry_Time": t.strftime("%H:%M"), "Entry_Price": round(entry_price, 2),
                    "Exit_Time": t.strftime("%H:%M"), "Exit_Price": round(exit_price, 2),
                    "Exit_Reason": exit_reason, "Gross_PnL_%": round(raw_pct, 4),
                    "Net_PnL_%": round(raw_pct - COST_PCT, 4),
                })
                pos = None
            else:
                if min(opens[i], closes[i]) <= ema9s[i] <= max(opens[i], closes[i]):
                    ema_exit_pending = True

        # PE: Red flip on i-2, Hold High <= midpoint on i-1, Entry on i Open
        elif st_dirs[i - 3] == 1 and st_dirs[i - 2] == -1 and highs[i - 1] <= midpoint:
            entry_price = float(opens[i])
            pos = {
                "side": "PE",
                "entry": entry_price,
                "entry_date": t.date(),
                "entry_time": t.strftime("%H:%M"),
                "target": entry_price * (1 - TARGET_PCT / 100.0),
                "sl": entry_price * (1 + STOPLOSS_PCT / 100.0),
            }
            if highs[i] >= pos["sl"] or lows[i] <= pos["target"]:
                exit_reason = "STOP LOSS" if highs[i] >= pos["sl"] else "TARGET"
                exit_price = pos["sl"] if exit_reason == "STOP LOSS" else pos["target"]
                raw_pct = (entry_price - exit_price) / entry_price * 100.0
                trades.append({
                    "Date": t.strftime("%Y-%m-%d"), "Symbol": symbol, "Side": "PE",
                    "Entry_Time": t.strftime("%H:%M"), "Entry_Price": round(entry_price, 2),
                    "Exit_Time": t.strftime("%H:%M"), "Exit_Price": round(exit_price, 2),
                    "Exit_Reason": exit_reason, "Gross_PnL_%": round(raw_pct, 4),
                    "Net_PnL_%": round(raw_pct - COST_PCT, 4),
                })
                pos = None
            else:
                if min(opens[i], closes[i]) <= ema9s[i] <= max(opens[i], closes[i]):
                    ema_exit_pending = True

    return trades


def fetch_dhan_1yr(dhan, sec_id, seg, inst_type, days=365):
    """Fetch up to 1 year of 5m candles from DhanHQ in 85-day chunks."""
    end_dt = datetime.now(IST)
    start_dt = end_dt - timedelta(days=days)
    dfs = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=85), end_dt)
        resp = dhan.intraday_minute_data(
            security_id=str(sec_id),
            exchange_segment=seg,
            instrument_type=inst_type,
            from_date=cur.strftime("%Y-%m-%d"),
            to_date=nxt.strftime("%Y-%m-%d"),
            interval=5,
        )
        if resp and resp.get("status") == "success":
            d = resp.get("data", {})
            if d and "close" in d and len(d["close"]) > 0:
                chunk = pd.DataFrame({
                    "Open": d["open"], "High": d["high"],
                    "Low": d["low"], "Close": d["close"],
                }, index=pd.to_datetime(d["timestamp"], unit="s").tz_localize("UTC").tz_convert(IST))
                dfs.append(chunk)
        cur = nxt + timedelta(days=1)
        time.sleep(0.35)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs).sort_index().loc[~pd.concat(dfs).index.duplicated(keep="first")]


def build_summary(trades_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, grp in trades_df.groupby("Symbol"):
        total = len(grp)
        wins = (grp["Net_PnL_%"] > 0).sum()
        losses = total - wins
        win_rate = wins / total * 100.0
        gross_sum = grp["Gross_PnL_%"].sum()
        net_sum = grp["Net_PnL_%"].sum()
        avg_net = grp["Net_PnL_%"].mean()
        gross_profit = grp.loc[grp["Net_PnL_%"] > 0, "Net_PnL_%"].sum()
        gross_loss = abs(grp.loc[grp["Net_PnL_%"] <= 0, "Net_PnL_%"].sum())
        pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else 99.99

        cum = grp["Net_PnL_%"].cumsum()
        dd = (cum - cum.cummax()).min()

        rows.append({
            "Symbol": sym,
            "Trades": total,
            "Wins": wins,
            "Losses": losses,
            "Win_Rate_%": round(win_rate, 2),
            "Gross_PnL_%": round(gross_sum, 2),
            "Net_PnL_%": round(net_sum, 2),
            "Avg_Net_%": round(avg_net, 4),
            "Profit_Factor": pf,
            "Max_DD_%": round(dd, 2),
        })
    return pd.DataFrame(rows).sort_values("Net_PnL_%", ascending=False)


def main():
    symbols = load_symbols()
    all_trades = []

    if DATA_SOURCE == "dhan":
        from dhanhq import dhanhq
        cid = os.getenv("DHAN_CLIENT_ID", "")
        tok = os.getenv("DHAN_ACCESS_TOKEN", "")
        if not cid or not tok:
            raise ValueError("DATA_SOURCE=dhan requires DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN secrets.")
        dhan = dhanhq(cid, tok)
        print("Downloading Dhan Security Master CSV for symbol mapping...", flush=True)
        master = pd.read_csv("https://images.dhan.co/api-data/api-scrip-master.csv", low_memory=False)
        eq_map = master[(master["SEM_EXM_EXCH_ID"] == "NSE") & (master["SEM_INSTRUMENT_NAME"] == "EQUITY")].set_index("SEM_TRADING_SYMBOL")["SEM_SMST_SECURITY_ID"].to_dict()

        for sym in symbols:
            clean = sym.replace(".NS", "")
            if sym == "^NSEI":
                sec_id, seg, inst = "13", "IDX_I", "INDEX"
            elif sym == "^NSEBANK":
                sec_id, seg, inst = "25", "IDX_I", "INDEX"
            elif clean in eq_map:
                sec_id, seg, inst = eq_map[clean], "NSE_EQ", "EQUITY"
            else:
                continue
            print(f"Fetching {LOOKBACK_DAYS}d 5m from Dhan: {sym}", flush=True)
            df = fetch_dhan_1yr(dhan, sec_id, seg, inst, days=LOOKBACK_DAYS)
            if not df.empty:
                all_trades.extend(backtest_symbol(sym, df))
    else:
        print(f"Yahoo Finance 5m Backtest (Max 60 days allowed by Yahoo) on {len(symbols)} symbols...", flush=True)
        for i in range(0, len(symbols), 40):
            batch = symbols[i:i + 40]
            try:
                data = yf.download(batch, period="60d", interval="5m", group_by="ticker", progress=False, threads=True)
                for sym in batch:
                    if sym in data and not data[sym].empty:
                        all_trades.extend(backtest_symbol(sym, data[sym]))
            except Exception as e:
                print(f"Batch error: {e}", flush=True)

    if not all_trades:
        print("No trades generated!", flush=True)
        return

    trades_df = pd.DataFrame(all_trades)
    summary_df = build_summary(trades_df)

    trades_df.to_csv("backtest_trades.csv", index=False)
    summary_df.to_csv("backtest_summary.csv", index=False)

    print("\n=== TOP 15 PERFORMERS ===", flush=True)
    print(summary_df.head(15).to_string(index=False), flush=True)
    print(f"\nSaved {len(trades_df)} trades to backtest_trades.csv and {len(summary_df)} symbols to backtest_summary.csv", flush=True)


if __name__ == "__main__":
    main()
