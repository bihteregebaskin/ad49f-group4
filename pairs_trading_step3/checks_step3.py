"""Checks that the step 3 code is correct.
Check C - one delayed trade with costs, redone by hand.
Check D - every trade: daily profits added up = the trade's return (with costs).
Check E - the 1-day delay is real: every trade opens exactly one trading day after
          the day its signal appeared, and the signal was really there on that day.
Check F - SPY's yearly growth (CAGR) recomputed straight from its prices.
"""
import numpy as np
import pandas as pd
import pairs_backtest as pb
from pathlib import Path

P = pb.load_prices(); sic = pb.load_sic()
COST = 0.0010
lines = []
def say(x=""):
    print(x); lines.append(str(x))

starts = pb.month_starts(P.index, pb.FORM_DAYS)

# ---------- Check C ----------
s = starts[100]
say(f"Check C: group starting {P.index[s].date()}, 1-day delay, 10 bps per side")
for a, b, sg in pb.select_pairs(P, s, sic):
    pnl, tr = pb.trade_pair(P, s, a, b, sg, delay=1, cost=COST)
    tr = [t for t in tr if t["reason"] == "converged"]
    if not tr:
        continue
    t = tr[0]; o, c, L, S = t["open"], t["close"], t["long"], t["short"]
    gross = (P.at[c, L] / P.at[o, L] - 1) - (P.at[c, S] / P.at[o, S] - 1)
    say(f"  Pair {a}/{b}: bought {L}, shorted {S}, opened {o.date()}, closed {c.date()}")
    say(f"  {L}: {P.at[o, L]:.2f} -> {P.at[c, L]:.2f} = {P.at[c, L]/P.at[o, L]-1:+.4%}")
    say(f"  {S}: {P.at[o, S]:.2f} -> {P.at[c, S]:.2f} = {P.at[c, S]/P.at[o, S]-1:+.4%}")
    say(f"  Before costs: {gross:+.4%}; costs: 4 x 0.10% = 0.40%; after costs: {gross - 4*COST:+.4%}")
    say(f"  Code says: {t['ret']:+.4%}")
    assert abs(gross - 4 * COST - t["ret"]) < 1e-12
    say("  MATCH")
    break

# ---------- Checks D and E ----------
bad_sum, bad_delay, n = 0, 0, 0
for s in starts:
    base = s - 1
    for a, b, sg in pb.select_pairs(P, s, sic):
        pnl, tr = pb.trade_pair(P, s, a, b, sg, delay=1, cost=COST)
        for t in tr:
            n += 1
            # D: sum of daily P&L from open day to close day (includes both cost charges)
            if abs(pnl[t["open"]:t["close"]].sum() - t["ret"]) > 1e-9:
                bad_sum += 1
            # E: signal day = trading day before the open day
            io = P.index.get_loc(t["open"]); sig = P.index[io - 1]
            gap = P.at[sig, a] / P[a].iloc[base] - P.at[sig, b] / P[b].iloc[base]
            if not (abs(gap) > 2 * sg and sig >= P.index[s]):
                bad_delay += 1
say()
say(f"Check D: {n} trades, daily P&L sum differs from trade return in {bad_sum}")
say(f"Check E: trades whose signal was NOT on the day before opening: {bad_delay}")
say("  PASS" if bad_sum == 0 and bad_delay == 0 else "  FAIL")

# ---------- Check F ----------
etf = pd.read_csv(pb.DATA / "etf_adj_close_matrix.csv", index_col=0, parse_dates=True)["SPY"]
P_end = P.index[-1]
spy = etf["2005-11-30":P_end]
# monthly report starts with December 2005, so start from the last close of November 2005
years = (spy.index[-1] - spy.index[0]).days / 365.25
cagr = (spy.iloc[-1] / spy.iloc[0]) ** (1 / years) - 1
say()
say(f"Check F: SPY {spy.index[0].date()} {spy.iloc[0]:.2f} -> {spy.index[-1].date()} {spy.iloc[-1]:.2f}, "
    f"{years:.2f} years -> CAGR {cagr:.2%}")
rep = pd.read_csv(Path(__file__).parent / "results" / "step3" / "risk_report.csv", index_col=0)
say(f"  risk_report.csv says {rep.loc['SPY buy-and-hold', 'CAGR %']:.2f}%")

open(Path(__file__).parent / "results" / "step3" / "checks_step3.txt", "w").write("\n".join(lines))
