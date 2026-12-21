"""
SURVIVORSHIP BIAS — the last "backtest lie", made concrete.

Our universe is TODAY's S&P 500. Every company that was dropped, went bankrupt, or
was acquired is missing. This module shows why that matters — and why free data
CANNOT fix it — in three parts:

  1. THE MISSING DATA   For the companies ACTUALLY removed from the S&P 500
                        (from Wikipedia's changes table), how many can we even get
                        prices for from Yahoo? (Answer: almost none.)
  2. THE SCALE          How many removals in our window, and why (distress vs M&A)?
  3. THE MAGNITUDE      A controlled illustration inside our own data: silently
                        dropping the eventual losers monotonically inflates returns.

Bottom line: you can measure your EXPOSURE to survivorship bias for free, but you
can't correct it without point-in-time data that includes the delisted names
(Sharadar / CRSP / WRDS). Treat every survivor-only backtest as optimistic.
"""

from io import StringIO
from pathlib import Path
import warnings

import requests
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline_backtest import load_adj, CAPITAL

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "outputs" / "survivorship"
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
HDR = {"User-Agent": "Mozilla/5.0"}
WINDOW_START = pd.Timestamp("2004-01-01")


COLS = ["date", "add_ticker", "add_name", "rem_ticker", "rem_name", "reason", "_j"]


def changes_table() -> pd.DataFrame:
    """The Wikipedia 'Selected changes to the S&P 500' table, located by CONTENT
    (not a hard-coded index, which broke when the page was restructured). Returns
    an EMPTY frame if Wikipedia no longer publishes a parseable changes table —
    the caller degrades gracefully rather than crashing."""
    try:
        html = requests.get(WIKI, headers=HDR, timeout=30).text
        tabs = pd.read_html(StringIO(html))
    except Exception:
        return pd.DataFrame(columns=COLS)
    for t in tabs:                                  # find the one with Added & Removed
        flat = " ".join(str(c) for c in t.columns).lower()
        if t.shape[1] >= 6 and "added" in flat and "removed" in flat:
            t = t.iloc[:, :7].copy()
            t.columns = COLS[:t.shape[1]]
            t["date"] = pd.to_datetime(t["date"], errors="coerce")
            return t[t["date"] >= WINDOW_START]
    return pd.DataFrame(columns=COLS)               # changes table no longer on the page


def categorize(reason: str) -> str:
    r = str(reason).lower()
    if any(k in r for k in ("acqui", "merg", "bought", "purchas", "buyout", "taken private", "take private")):
        return "acquired / merged"
    if any(k in r for k in ("bankrupt", "chapter 11", "distress", "delist", "liquidat")):
        return "bankruptcy / distress"
    if "market cap" in r or "market capitalization" in r:
        return "market-cap decline (shrank out)"
    if "spun off" in r or "spin-off" in r or "spinoff" in r:
        return "spin-off / restructuring"
    return "other / unspecified"


def _availability(tickers) -> dict:
    """Check Yahoo data availability, with a delay to avoid rate-limit false negatives."""
    import time
    avail, missing = [], []
    for t in tickers:
        try:
            df = yf.Ticker(t).history(start="2004-01-01", auto_adjust=False)
            (avail if not df.empty else missing).append(t)
        except Exception:
            missing.append(t)
        time.sleep(0.5)
    return {"avail": avail, "missing": missing}


def part1_missing(removed_df) -> dict:
    """Compare data availability by EXIT TYPE: companies whose ticker was delisted
    (acquired/merged/bankrupt) vs companies that just shrank out but still trade."""
    gone = (removed_df[removed_df.category.isin(
        ["acquired / merged", "bankruptcy / distress"])]
        ["rem_ticker"].astype(str).str.upper().unique().tolist())
    shrank = (removed_df[removed_df.category == "market-cap decline (shrank out)"]
              ["rem_ticker"].astype(str).str.upper().unique().tolist())
    return {"gone": _availability(gone[:15]), "shrank": _availability(shrank[:15])}


def part3_magnitude(adj: pd.DataFrame) -> pd.DataFrame:
    """Within our survivors, drop the bottom-f eventual performers (hindsight) and
    recompute an equal-weight buy-and-hold CAGR. Shows the inflation direction."""
    start = adj.index[0]
    present = adj.loc[start].dropna().index
    p0 = adj.loc[start, present]
    total_ret = adj[present].iloc[-1] / p0 - 1          # full-period return (hindsight)
    years = (adj.index[-1] - start).days / 365.25

    rows = []
    for f in (0.0, 0.05, 0.10, 0.20, 0.30, 0.40):
        keep = total_ret.sort_values(ascending=False).index[:int(len(total_ret) * (1 - f))]
        shares = (CAPITAL / len(keep)) / p0[keep]
        eq = (adj[keep] * shares).sum(axis=1, min_count=1)
        cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1
        rows.append({"dropped_worst": f, "n_held": len(keep), "CAGR": cagr})
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ch = changes_table()
    have_changes = not ch.empty
    counts = None

    if have_changes:
        removed = ch.dropna(subset=["rem_ticker"]).copy()
        removed["category"] = removed["reason"].map(categorize)

        # ---------- PART 1 ----------
        print("=" * 68)
        print("1. THE MISSING DATA — can we get the removed companies from Yahoo?")
        res = part1_missing(removed)
        for key, label in [("gone", "acquired / merged / bankrupt (ticker DELISTED)"),
                           ("shrank", "market-cap decline (still trading)")]:
            a, m = len(res[key]["avail"]), len(res[key]["missing"])
            tot = a + m
            if tot:
                print(f"   {label}: MISSING {m}/{tot} ({m/tot:.0%})")
        print(f"   Missing (delisted) examples: {res['gone']['missing'][:10]}")
        print("   -> Acquisitions & failures take their price history WITH them — gone from")
        print("      free data. Companies that merely shrank still trade, so you CAN get")
        print("      them — but today's S&P-500 list omits them anyway.")

        # ---------- PART 2 ----------
        print("\n" + "=" * 68)
        print("2. THE SCALE — how many removals, and why?")
        counts = removed["category"].value_counts()
        print(f"   {len(removed)} companies removed from the S&P 500 since 2004:")
        for cat, c in counts.items():
            print(f"     {c:4}  {cat}")
        distress = counts.get("bankruptcy / distress", 0) + counts.get("market-cap decline (shrank out)", 0)
        print(f"   ~{distress} were distress/decline exits — the clearest survivorship losers,")
        print("   and our dataset contains NONE of them.")
        removed[["date", "rem_ticker", "rem_name", "category"]].to_csv(OUT / "removed_companies.csv", index=False)
    else:
        print("=" * 68)
        print("1-2. THE FREE CHANGES LIST ITSELF IS GONE.")
        print("   Wikipedia no longer publishes a machine-readable S&P 500 'changes'")
        print("   table, so free data can't even MEASURE removals this way anymore —")
        print("   a reminder that free sources decay. The authoritative, survivorship-")
        print("   FREE record (and the actual fix) now comes from Sharadar — see the")
        print("   next section (survivorship_free.py), which both measures AND corrects it.")

    # ---------- PART 3 (always runs — needs only local price data) ----------
    print("\n" + "=" * 68)
    print("3. THE MAGNITUDE — a controlled illustration inside our own data")
    adj = load_adj()
    mag = part3_magnitude(adj)
    base = mag.loc[mag.dropped_worst == 0, "CAGR"].iloc[0]
    print("   Equal-weight buy-and-hold, progressively excluding the worst eventual")
    print("   performers (what a biased dataset silently does):")
    for _, r in mag.iterrows():
        print(f"     drop worst {r.dropped_worst*100:4.0f}%  ->  {r.n_held:3.0f} names  "
              f"CAGR {r.CAGR*100:5.1f}%   (+{(r.CAGR-base)*100:.1f} pts)")
    print("   Every exclusion inflates returns. Real datasets exclude the FAILURES —")
    print("   disproportionately the worst names — so the true bias points the same way.")

    # ---------- charts (2-panel if we have change reasons, else magnitude-only) ----------
    if have_changes and counts is not None:
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        counts.sort_values().plot.barh(ax=ax[0], color="#c0504d")
        ax[0].set_title("Why S&P 500 companies were removed (since 2004)")
        ax[0].set_xlabel("number of companies (all missing from our data)")
        axm = ax[1]
    else:
        fig, axm = plt.subplots(figsize=(7, 5))
    axm.plot(mag["dropped_worst"] * 100, mag["CAGR"] * 100, "o-", lw=2, color="#4472c4")
    axm.set_title("Silently dropping losers inflates returns")
    axm.set_xlabel("% of worst eventual performers excluded (hindsight)")
    axm.set_ylabel("Equal-weight buy-&-hold CAGR (%)")
    axm.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "survivorship.png", dpi=120, bbox_inches="tight")

    mag.to_csv(OUT / "magnitude_illustration.csv", index=False)
    print("\n" + "=" * 68)
    print("BOTTOM LINE: free data lets you MEASURE your exposure, not CORRECT it.")
    print("A true fix needs point-in-time data with delisted names (Sharadar/CRSP/WRDS).")
    print(f"\nSaved -> {OUT}/survivorship.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
