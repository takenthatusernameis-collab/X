"""Read-only diagnostic: framework momentum/reversal signal composition."""
import sys
sys.path.insert(0, ".")
import research.backtest as bt

for ticker in ["AMZN", "AAPL", "JPM"]:
    bars, _ = bt.load_ticker(ticker)
    closes = bars.closes_array()
    s = bt.momentum_signals(closes, 5)
    w = [x.weight for x in s]
    print(f"{ticker}: long={sum(1 for x in w if x>0)} short={sum(1 for x in w if x<0)} neutral={sum(1 for x in w if x==0)} total={len(w)}")

bars, _ = bt.load_ticker("AMZN")
mr = bt.mean_reversion_signals(bars.closes_array(), 5)
w = [x.weight for x in mr]
print(f"AMZN mean_reversion: long={sum(1 for x in w if x>0)} short={sum(1 for x in w if x<0)} neutral={sum(1 for x in w if x==0)}")
