"""Step 2 (data pipeline + first backtest): rival pairs vs. buying and holding SPY.
Results go to results/."""
import pandas as pd
from pathlib import Path
import pairs_backtest as pb

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

# 1) Load the class data
P = pb.load_prices()                       # daily prices, adjusted for splits + dividends
sic = pb.load_sic()                        # industry code of each company
fac = pd.read_csv(pb.DATA / "factors.csv", index_col=0, parse_dates=True)
etf = pd.read_csv(pb.DATA / "etf_adj_close_matrix.csv", index_col=0, parse_dates=True)

# 2) Run the strategy
daily, trades = pb.run(P, sic)
trades.to_csv(OUT / "trades.csv", index=False)

# 3) Benchmark: buy SPY (the S&P 500 fund) and hold it, same dates.
#    We subtract the cash (risk-free) rate so both are "return above cash".
#    The cash-rate file ends 30 Sep 2026, so for the last weeks we reuse the last known rate.
rf = fac["RF"].reindex(etf.index).ffill()
spy = (etf["SPY"].pct_change() - rf).dropna()
spy = spy[(spy.index >= daily.index[0]) & (spy.index <= daily.index[-1])]

rows = {
    "Rival pairs (no costs yet)": pb.stats(daily, trades),
    "Benchmark: SPY buy-and-hold": pb.stats(spy, None),
}
table = pd.DataFrame(rows).T.round(2)
table.to_csv(OUT / "summary_step2.csv")
print("Period:", daily.index[0].date(), "to", daily.index[-1].date())
print(table.to_string())
