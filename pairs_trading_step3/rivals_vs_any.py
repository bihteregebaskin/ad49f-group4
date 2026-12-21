"""Question 1 of our proposal: does pairing real RIVALS beat the original study's method
of pairing ANY two stocks (Gatev, Goetzmann and Rouwenhorst, 2006)?

This file adds a test only. It does not change pairs_backtest.py; it reuses its
trade_pair() so both methods trade with exactly the same rules.

  RIVALS = our method: the two companies must share a 4-digit SIC industry code.
  ANY    = original method: any two stocks, from the same list of stocks
           (only stocks that have an SIC code, so both methods pick from the same pool),
           still never two share classes of the same company.

Both are run twice: step 2 settings (same-day, no costs) and the step 3 main case
(1-day delay, 10 bps per buy or sell). Results go to results/rivals_vs_any/.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import pairs_backtest as pb

OUT = Path(__file__).parent / "results" / "rivals_vs_any"
OUT.mkdir(parents=True, exist_ok=True)

P = pb.load_prices()
sic = pb.load_sic()
CIK = pb.CIK
fac = pd.read_csv(pb.DATA / "factors.csv", index_col=0, parse_dates=True)
etf = pd.read_csv(pb.DATA / "etf_adj_close_matrix.csv", index_col=0, parse_dates=True)
POOL = [t for t in P.columns if t in sic.index and not pd.isna(sic[t])]


def select_any(P, s):
    """Original method: the 20 closest pairs among ALL stocks in the pool.
    Uses ONLY prices from days s-252 .. s-1, like select_pairs()."""
    form = P[POOL].iloc[s - pb.FORM_DAYS:s].dropna(axis=1, how="any")
    norm = form / form.iloc[0]
    X = norm.values
    sq = (X ** 2).sum(0)
    D = sq[:, None] + sq[None, :] - 2 * X.T @ X        # D[i, j] = sum of squared gaps
    cols = list(norm.columns)
    cik = np.array([CIK.get(c) for c in cols])
    iu, ju = np.triu_indices(len(cols), k=1)
    d = D[iu, ju]
    ok = cik[iu] != cik[ju]                             # not the same company
    iu, ju, d = iu[ok], ju[ok], d[ok]
    best = np.argsort(d)[:pb.N_PAIRS]
    out = []
    for k in best:
        a, b = sorted((cols[iu[k]], cols[ju[k]]))
        out.append((a, b, (norm[a] - norm[b]).std()))
    return out


def run_any(delay, cost):
    """Same as pb.run(), only the pair picking is different."""
    starts = pb.month_starts(P.index, pb.FORM_DAYS)
    groups, trades, same_industry = {}, [], 0
    for s in starts:
        pnls = []
        for a, b, sg in select_any(P, s):
            same_industry += int(sic.get(a) == sic.get(b))
            pnl, tr = pb.trade_pair(P, s, a, b, sg, delay, cost)
            pnls.append(pnl)
            for x in tr:
                x["group_start"] = P.index[s]
            trades += tr
        groups[P.index[s]] = pd.concat(pnls, axis=1).sum(1) / pb.N_PAIRS
    daily = pd.DataFrame(groups).sum(1) / 12.0
    daily = daily[daily.index >= P.index[starts[11]]]
    share_same = same_industry / (len(starts) * pb.N_PAIRS) * 100
    return daily, pd.DataFrame(trades), share_same


def to_month(d):
    return (1 + d).groupby(d.index.to_period("M")).prod() - 1


if __name__ == "__main__":
    # check: the fast formula gives the same picks as adding up the gaps one pair at a time
    s = pb.month_starts(P.index, pb.FORM_DAYS)[100]
    form = P[POOL].iloc[s - pb.FORM_DAYS:s].dropna(axis=1, how="any"); norm = form / form.iloc[0]
    fast = [(a, b) for a, b, _ in select_any(P, s)]
    slow_ssd = {}
    cols = sorted(norm.columns)
    for i in range(len(cols)):
        xi = norm[cols[i]].values
        for j in range(i + 1, len(cols)):
            if CIK.get(cols[i]) != CIK.get(cols[j]):
                slow_ssd[(cols[i], cols[j])] = ((xi - norm[cols[j]].values) ** 2).sum()
    slow = sorted(slow_ssd, key=slow_ssd.get)[:pb.N_PAIRS]
    print("Check: fast and slow pair picks identical =", set(fast) == set(slow))

    rf_d = fac["RF"].reindex(etf.index).ffill()
    spy_d = etf["SPY"].pct_change()
    rows, crash_rows = {}, []
    crashes = [("2008 financial crisis", "2007-10-09", "2009-03-09"),
               ("COVID crash", "2020-02-19", "2020-03-23"),
               ("2022 sell-off", "2022-01-03", "2022-10-12")]   # SPY peak and bottom, from results/step3/crashes.csv
    for label, (delay, cost) in {"step 2 settings (same-day, no costs)": (0, 0.0),
                                 "step 3 main (1-day delay, 10 bps)": (1, 0.0010)}.items():
        for method in ["Rivals", "Any two stocks"]:
            if method == "Rivals":
                d, t = pb.run(P, sic, delay=delay, cost=cost); share = 100.0
            else:
                d, t, share = run_any(delay, cost)
            rf = rf_d.reindex(d.index)
            m_ex = to_month(d + rf) - to_month(rf)
            eq = (1 + to_month(d + rf)).cumprod()
            name = f"{method}, {label}"
            rows[name] = {
                "Return above cash %/yr": m_ex.mean() * 12 * 100,
                "Sharpe": m_ex.mean() / m_ex.std() * np.sqrt(12),
                "Max drawdown %": (eq / eq.cummax() - 1).min() * 100,
                "Trades": len(t),
                "Winning trades %": (t["ret"] > 0).mean() * 100,
                "Avg trade %": t["ret"].mean() * 100,
                "Trades closed by prices meeting %": (t["reason"] == "converged").mean() * 100,
                "Picked pairs in same industry %": share,
            }
            if label.startswith("step 3"):
                for c, pk, tr in crashes:
                    g = ((1 + (d + rf)[pk:tr].iloc[1:]).prod() - 1) * 100
                    crash_rows.append({"Crash": c, "Method": method, "Return %": g})
            print("done:", name)
    res = pd.DataFrame(rows).T.round(2)
    res.to_csv(OUT / "rivals_vs_any.csv")
    cr = pd.DataFrame(crash_rows).pivot(index="Crash", columns="Method", values="Return %").round(1)
    cr.to_csv(OUT / "crashes_rivals_vs_any.csv")
    pd.set_option("display.width", 250)
    print(res.to_string()); print(cr.to_string())
