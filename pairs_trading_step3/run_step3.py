"""Step 3 (risk & cost layer): make the rival-pairs backtest realistic and measure its risk.
Template: the instructor's risk_cost_layer.py (cost levels, volatility targeting,
risk report). Results go to results/step3/.

What changes compared with step 2:
  1. SLIPPAGE: we see the signal at the close and trade at the NEXT day's close (1-day delay).
  2. COSTS: every buy or sell of a stock costs a fee. Tested at 0, 10, 25 and 50 basis points
     per side (1 basis point = 0.01%). Main case: 10 bps, the instructor's own default.
     One pair trade = 4 transactions, so 10 bps per side = 0.40% per pair trade.
  3. POSITION SIZING: volatility targeting, same settings as the instructor (aim for 12% a
     year, use the past 12 months of risk known up to last month, at most 2x).
  4. RISK REPORT: same measures as the instructor, plus beta, market crashes and a
     split of the period into two halves.

Money: long $1 + short $1 needs no money of its own, so the group's cash sits in the
bank and earns the risk-free (cash) rate. Total return = cash rate + pairs profit.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pairs_backtest as pb

OUT = Path(__file__).parent / "results" / "step3"
OUT.mkdir(parents=True, exist_ok=True)
MAIN_COST = 0.0010                     # 10 bps per side (instructor's default)
TARGET_VOL, VOL_WINDOW, LEV_CAP = 0.12, 12, 2.0   # instructor's settings

# ---------------- data ----------------
P = pb.load_prices()
sic = pb.load_sic()
fac = pd.read_csv(pb.DATA / "factors.csv", index_col=0, parse_dates=True)
etf = pd.read_csv(pb.DATA / "etf_adj_close_matrix.csv", index_col=0, parse_dates=True)
rf_d = fac["RF"].reindex(etf.index).ffill()        # last known rate reused after 30 Sep 2026
spy_d = etf["SPY"].pct_change()


def to_month(daily):
    """Daily returns -> monthly returns (compounded)."""
    return (1 + daily).groupby(daily.index.to_period("M")).prod() - 1


def risk_report(total_m, rf_m):
    """Same measures as the instructor's risk_report(), on monthly returns."""
    r = total_m.dropna()
    ex = r - rf_m.reindex(r.index)
    eq = (1 + r).cumprod()
    # years from real calendar days, like the instructor (the last month can be partial)
    first = r.index[0].start_time - pd.Timedelta(days=1)
    last = min(r.index[-1].end_time.normalize(), end)
    years = (last - first).days / 365.25
    dd = eq / eq.cummax() - 1
    cagr = eq.iloc[-1] ** (1 / years) - 1
    down = ex[ex < 0].std()
    return {
        "CAGR %": cagr * 100,
        "Return above cash %/yr": ex.mean() * 12 * 100,
        "Ann. vol %": r.std() * np.sqrt(12) * 100,
        "Sharpe": ex.mean() / ex.std() * np.sqrt(12),
        "Sortino": ex.mean() / down * np.sqrt(12),
        "Max drawdown %": dd.min() * 100,
        "Calmar": cagr / abs(dd.min()),
        "% positive months": (r > 0).mean() * 100,
        "Worst month %": r.min() * 100,
    }


# ---------------- 1+2: delay and costs ----------------
variants = {
    "Step 2 (same-day, no costs)": (0, 0.0),
    "1-day delay, no costs": (1, 0.0),
    "1-day delay, 10 bps (MAIN)": (1, 0.0010),
    "1-day delay, 25 bps": (1, 0.0025),
    "1-day delay, 50 bps": (1, 0.0050),
}
daily_ex, trade_tables = {}, {}
for name, (delay, cost) in variants.items():
    d, t = pb.run(P, sic, delay=delay, cost=cost)
    daily_ex[name], trade_tables[name] = d, t
    print("done:", name)

start, end = daily_ex["Step 2 (same-day, no costs)"].index[[0, -1]]
rf_d = rf_d[start:end]
rf_m = to_month(rf_d)
spy_m = to_month(spy_d[start:end])
main_ex_d = daily_ex["1-day delay, 10 bps (MAIN)"]

# ---------------- 3: volatility targeting (on the pairs profit, not on the cash) ----------
main_ex_m = to_month(main_ex_d)                      # pairs profit per month (above cash)
roll = main_ex_m.rolling(VOL_WINDOW).std() * np.sqrt(12)
lev = (TARGET_VOL / roll).clip(upper=LEV_CAP).shift(1)   # decided with data up to last month
lev = lev.fillna(1.0)                                    # first 12 months: no history yet -> 1x
vt_ex_m = lev * main_ex_m

# ---------------- 4: risk report ----------------
rows = {}
for name, d in daily_ex.items():
    rows[name] = risk_report(to_month(d + rf_d), rf_m)
rows["MAIN + volatility targeting (max 2x)"] = risk_report(vt_ex_m + rf_m, rf_m)
rows["SPY buy-and-hold"] = risk_report(spy_m, rf_m)
risk = pd.DataFrame(rows).T
# beta = how much the strategy moves when SPY moves 1% (monthly, above cash)
spy_ex_m = spy_m - rf_m
for name in risk.index:
    if name == "SPY buy-and-hold":
        r_ex = spy_ex_m
    elif name.startswith("MAIN +"):
        r_ex = vt_ex_m
    else:
        r_ex = to_month(daily_ex[name] + rf_d) - rf_m
    risk.loc[name, "Beta to SPY"] = np.cov(r_ex, spy_ex_m)[0, 1] / spy_ex_m.var()
for name, t in trade_tables.items():
    risk.loc[name, "Trades"] = len(t)
    risk.loc[name, "Winning trades %"] = (t["ret"] > 0).mean() * 100
    risk.loc[name, "Avg trade after costs %"] = t["ret"].mean() * 100
risk = risk.round(2)
risk.to_csv(OUT / "risk_report.csv")

# leverage actually used
lev_info = pd.Series({"average leverage": lev.mean(), "share of months at the 2x cap %": (lev >= LEV_CAP - 1e-9).mean() * 100}).round(2)
lev_info.to_csv(OUT / "vol_target_leverage.csv", header=["value"])

# ---------------- crashes: SPY's worst fall inside each window ----------------
def crash_window(lo, hi):
    s = (1 + spy_d[lo:hi].fillna(0)).cumprod()
    dd = s / s.cummax() - 1
    trough = dd.idxmin()
    peak = s[:trough].idxmax()
    return peak, trough

crash_rows = []
for label, lo, hi in [("2008 financial crisis", "2007-01-01", "2009-12-31"),
                      ("COVID crash", "2020-01-01", "2020-12-31"),
                      ("2022 sell-off", "2022-01-01", "2022-12-31")]:
    pk, tr = crash_window(lo, hi)
    def grow(d):  # total return from the day after the peak to the trough
        return ((1 + d[pk:tr].iloc[1:]).prod() - 1) * 100
    crash_rows.append({"Crash": label, "SPY peak": pk.date(), "SPY bottom": tr.date(),
                       "SPY %": grow(spy_d), "Pairs MAIN %": grow(main_ex_d + rf_d)})
crash = pd.DataFrame(crash_rows).round(1)
crash.to_csv(OUT / "crashes.csv", index=False)

# ---------------- two halves of the period (same rules, no re-tuning) ----------------
half = []
for label, lo, hi in [("Dec 2005 - Dec 2015", "2005-12", "2015-12"), ("Jan 2016 - Dec 2026", "2016-01", "2026-12")]:
    m = to_month(main_ex_d + rf_d)[lo:hi]
    rr = risk_report(m, rf_m)
    sp = risk_report(spy_m[lo:hi], rf_m)
    half.append({"Period": label, "Pairs MAIN above cash %/yr": rr["Return above cash %/yr"],
                 "Pairs MAIN Sharpe": rr["Sharpe"], "SPY above cash %/yr": sp["Return above cash %/yr"],
                 "SPY Sharpe": sp["Sharpe"]})
half = pd.DataFrame(half).round(2)
half.to_csv(OUT / "two_halves.csv", index=False)

trade_tables["1-day delay, 10 bps (MAIN)"].to_csv(OUT / "trades_main.csv", index=False)

# ---------------- charts (static PNG, light background) ----------------
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
plt.rcParams.update({"axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
                     "ytick.color": GRAY, "axes.spines.top": False, "axes.spines.right": False})
curves = {
    "SPY buy-and-hold": (1 + spy_m).cumprod(),
    "Pairs, step 2 (same-day, no costs)": (1 + to_month(daily_ex["Step 2 (same-day, no costs)"] + rf_d)).cumprod(),
    "Pairs MAIN (1-day delay, 10 bps)": (1 + to_month(main_ex_d + rf_d)).cumprod(),
}
colors = [ORANGE, AQUA, BLUE]
fig, ax = plt.subplots(figsize=(10, 5.5))
for (name, c), col in zip(curves.items(), colors):
    x = c.index.to_timestamp()
    ax.plot(x, c.values, color=col, lw=2)
    ax.annotate(f"{name}  ${c.iloc[-1]:.2f}", (x[-1], c.iloc[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK, fontsize=9)
ax.set_yscale("log")
ax.set_ylabel("Value of $1 invested (log scale)")
ax.set_title("Growth of $1, Dec 2005 to Dec 2026 (cash interest included)", color=INK, loc="left")
ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
ax.set_xlim(right=ax.get_xlim()[1] + 2600)
ax.set_xticks(pd.to_datetime(["2006-01-01", "2010-01-01", "2014-01-01", "2018-01-01", "2022-01-01", "2026-01-01"]))
ax.set_xticklabels(["2006", "2010", "2014", "2018", "2022", "2026"])
fig.savefig(OUT / "growth.png", dpi=130, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(10, 4.5))
for name, col in [("SPY buy-and-hold", ORANGE), ("Pairs MAIN (1-day delay, 10 bps)", BLUE)]:
    c = curves[name]; dd = (c / c.cummax() - 1) * 100
    x = dd.index.to_timestamp()
    ax.plot(x, dd.values, color=col, lw=2, label=name)
ax.legend(loc="lower left", frameon=False, fontsize=9)
ax.set_ylabel("Drop from previous high (%)")
ax.set_title("Drawdowns: how far each fell from its last peak (monthly)", color=INK, loc="left")
ax.grid(True, color="#e6e6e6", lw=0.8)
fig.savefig(OUT / "drawdowns.png", dpi=130, bbox_inches="tight")

pd.set_option("display.width", 250)
print("\nPeriod:", start.date(), "to", end.date())
print(risk.to_string())
print("\n", lev_info.to_string())
print("\n", crash.to_string(index=False))
print("\n", half.to_string(index=False))
