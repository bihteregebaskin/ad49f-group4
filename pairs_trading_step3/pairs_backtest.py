"""
AD 49F - Group 4 - Rival Pairs Trading backtest (step 2)
Rules copied from Gatev, Goetzmann & Rouwenhorst (2006).
Our twist: only pair companies that are real rivals (same SEC industry code, "SIC").

Plain-English summary of what this file does:
  1. Every month, look back 12 months (252 trading days) = "formation period".
  2. Start every stock's price at 1 so they are comparable ("normalize").
  3. For each rival pair, add up the squared gaps between the two lines
     every day ("SSD" = sum of squared differences). Small SSD = they move together.
  4. Keep the 20 pairs with the smallest SSD.
  5. Next 12 months (252 trading days) = "trading period". If the two lines move
     apart by more than 2 x their normal wobble (standard deviation of the gap
     in the formation period), buy the one that is lower and short the higher one.
  6. Close when the lines cross again, or when the 12 months end.
  7. A new group of 20 pairs starts every month, so 12 groups run at once.
     Each group gets 1/12 of the money; each pair inside gets 1/20 of that.

Nothing in steps 1-4 is allowed to see data from the trading period (no look-ahead).
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path(__file__).parent / "data"

FORM_DAYS = 252      # 12 months of trading days
TRADE_DAYS = 252     # 12 months of trading days (we keep each pair for a year)
N_PAIRS = 20         # pairs per monthly group (same as the paper)
OPEN_K = 2.0         # open when gap > 2 standard deviations (same as the paper)


def load_prices():
    p = pd.read_csv(DATA / "adj_close_matrix.csv", index_col=0, parse_dates=True)
    return p.sort_index()


def load_sic():
    m = pd.read_csv(DATA / "company_metadata.csv")
    return m.set_index("ticker")["sic"]


def load_cik():
    """CIK = the SEC's ID number for a company. Two tickers with the same CIK are
    the SAME company (e.g. GOOG and GOOGL are both Alphabet), so they are not rivals."""
    m = pd.read_csv(DATA / "company_metadata.csv")
    return m.set_index("ticker")["cik"]


CIK = load_cik()


def month_starts(index, first_allowed):
    """First trading day of every month, starting after we have 12 months of history."""
    s = pd.Series(index, index=index)
    firsts = s.groupby([index.year, index.month]).first()
    return [index.get_loc(d) for d in firsts if index.get_loc(d) >= first_allowed]


def candidate_pairs(tickers, sic):
    """All rival pairs: same 4-digit SIC industry code, different companies."""
    groups = {}
    for t in tickers:
        if t in sic.index and not pd.isna(sic[t]):
            groups.setdefault(int(sic[t]), []).append(t)
    pairs = []
    for g in groups.values():
        g = sorted(g)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if CIK.get(g[i]) == CIK.get(g[j]):
                    continue   # same company, two share classes -> skip
                pairs.append((g[i], g[j]))
    return pairs


def select_pairs(P, s, sic):
    """Pick pairs using ONLY prices from days s-252 .. s-1 (formation period).
    Returns list of (stock_a, stock_b, sigma)."""
    form = P.iloc[s - FORM_DAYS:s]
    form = form.dropna(axis=1, how="any")          # need full 12 months of data
    norm = form / form.iloc[0]                     # every stock starts at 1
    pairs = candidate_pairs(list(norm.columns), sic)
    ssd = [((norm[a] - norm[b]) ** 2).sum() for a, b in pairs]
    chosen = [pairs[i] for i in np.argsort(ssd)[:N_PAIRS]]
    return [(a, b, (norm[a] - norm[b]).std()) for a, b in chosen]


def trade_pair(P, s, a, b, sigma, delay=0, cost=0.0):
    """Simulate one pair over its 12-month trading period.
    The signal is checked at each day's closing price.
      delay=0: we trade at that same closing price (step 2, optimistic).
      delay=1: we trade at the NEXT day's closing price (step 3, realistic:
               you only see the signal after the market has closed).
      cost   : trading cost per $1 traded, per stock, per buy or sell
               (0.001 = 0.10% = 10 basis points). One full trade = 4 transactions
               (open long, open short, close long, close short) = 4 x cost.
    Returns daily profit per $1 on each side, plus a list of trades."""
    end = min(s + TRADE_DAYS, len(P))
    days = P.index[s:end]
    pa = P[a].iloc[s - 1:end].values   # include day s-1 as the starting point
    pb = P[b].iloc[s - 1:end].values
    gap = pa / pa[0] - pb / pb[0]      # both lines restart at 1; gap[0] = 0
    n = len(days)
    pnl = np.zeros(n)                  # pnl[i] is for day days[i]
    trades = []
    pos, entry, open_sign = 0, None, 0   # pos +1 = long a/short b, -1 = long b/short a
    pending = None                       # order waiting for tomorrow (delay=1 only)

    def do_open(t, sign):
        nonlocal pos, entry, open_sign
        pos = -1 if sign > 0 else 1          # a is higher -> short a, long b
        entry, open_sign = t, sign
        pnl[t - 1] -= 2 * cost               # buy one stock + short the other
        trades.append({"pair": f"{a}/{b}", "open": days[t - 1],
                       "long": a if pos == 1 else b, "short": b if pos == 1 else a})

    def do_close(t, reason):
        nonlocal pos
        long_p, short_p = (pa, pb) if pos == 1 else (pb, pa)
        pnl[t - 1] -= 2 * cost               # sell the long + buy back the short
        trades[-1].update(close=days[t - 1], reason=reason,
                          ret=long_p[t] / long_p[entry] - short_p[t] / short_p[entry] - 4 * cost)
        pos = 0

    # t=0 is day s-1, t=i+1 is days[i]
    for t in range(1, n + 1):
        i = t - 1
        # 1) today's profit or loss if a trade is open
        if pos != 0 and not (np.isnan(pa[t]) or np.isnan(pb[t])):
            long_p, short_p = (pa, pb) if pos == 1 else (pb, pa)
            pnl[i] += (long_p[t] - long_p[t - 1]) / long_p[entry] \
                    - (short_p[t] - short_p[t - 1]) / short_p[entry]
        if np.isnan(gap[t]):
            continue
        last_day = (t == n)

        # 2) carry out yesterday's order at today's close (delay=1 only)
        if pending is not None:
            kind, val = pending
            pending = None
            if kind == "open":
                do_open(t, val)
                continue                     # a fresh trade is not judged on its first day
            do_close(t, val)

        # 3) decide at today's close
        if pos == 0 and abs(gap[t]) > OPEN_K * sigma:
            if delay == 0 and not last_day:
                do_open(t, np.sign(gap[t]))
            elif delay == 1 and t + 1 < n:   # need tomorrow to open and a day after to trade
                pending = ("open", np.sign(gap[t]))
        elif pos != 0 and np.sign(gap[t]) != open_sign:   # lines crossed
            if delay == 1 and not last_day:
                pending = ("close", "converged")
            else:
                do_close(t, "converged")
        elif pos != 0 and last_day:                       # 12 months are over
            do_close(t, "time limit")                     # known in advance, no delay

    return pd.Series(pnl, index=days), trades


def run(P, sic, delay=0, cost=0.0):
    """Whole strategy: a new group of 20 pairs every month, 12 groups alive at once."""
    starts = month_starts(P.index, FORM_DAYS)
    group_returns, all_trades = {}, []
    for s in starts:
        pnls = []
        for a, b, sigma in select_pairs(P, s, sic):
            pnl, tr = trade_pair(P, s, a, b, sigma, delay, cost)
            pnls.append(pnl)
            for x in tr:
                x["group_start"] = P.index[s]
            all_trades += tr
        # every pair gets 1/20 of the group's money even if it never trades
        group_returns[P.index[s]] = pd.concat(pnls, axis=1).sum(1) / N_PAIRS
    G = pd.DataFrame(group_returns)       # days x groups
    daily = G.sum(1) / 12.0               # each group has 1/12 of the money
    # report only once all 12 groups are running (skip the first 11 warm-up months)
    daily = daily[daily.index >= P.index[starts[11]]]
    return daily, pd.DataFrame(all_trades)


def stats(r, trades):
    """How much the strategy made, and how its trades went.
    r = daily return already ABOVE the risk-free (cash) rate
    (long $1 + short $1 needs no money of its own, so it is an 'excess' return)."""
    r = r.dropna()
    out = {
        "Annual return above cash %": r.mean() * 252 * 100,
        "Growth of $1": (1 + r).cumprod().iloc[-1],
    }
    if trades is not None and len(trades):
        out["Trades"] = len(trades)
        out["Winning trades %"] = (trades["ret"] > 0).mean() * 100
        out["Avg return per trade %"] = trades["ret"].mean() * 100
    return out
