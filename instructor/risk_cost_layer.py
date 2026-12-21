"""
RISK & COST LAYER (Milestone 3) — make the momentum evaluation honest & managed.

Three parts:
  1. COST SENSITIVITY  — how fast does the edge erode as trading cost rises?
                         (0, 10, 25, 50 bps per side)
  2. POSITION SIZING via VOLATILITY TARGETING — scale exposure to a 12%/yr vol
     target using TRAILING (lagged) realized vol, so the big drawdowns shrink.
     Leverage capped at 2x. CAVEAT: borrowing cost of leverage is ignored here.
  3. FULL RISK REPORT  — CAGR, vol, Sharpe, Sortino, max drawdown, Calmar,
     % positive months, worst month — plus an underwater (drawdown) chart.

No look-ahead: vol-target leverage at month t uses vol known through t-1.
Survivorship bias still present (universe = today's S&P 500).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline_backtest import load_adj, load_spy, load_rf, CAPITAL
from momentum_strategy import run_backtest, month_end_dates

OUT = Path(__file__).resolve().parent.parent / "outputs" / "risk_cost"
TARGET_VOL = 0.12     # annualized
VOL_WINDOW = 12       # months of trailing vol
LEV_CAP = 2.0


def risk_report(r: pd.Series) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = (r.index[-1] - r.index[0]).days / 365.25
    dd = eq / eq.cummax() - 1
    ex = r - load_rf(r.index, 12)          # excess return over the real risk-free rate
    downside = ex[ex < 0].std()
    cagr = eq.iloc[-1] ** (1 / years) - 1
    return {
        "CAGR":          cagr,
        "Ann. vol":      r.std() * np.sqrt(12),
        "Sharpe":        ex.mean() / ex.std() * np.sqrt(12),
        "Sortino":       ex.mean() / downside * np.sqrt(12) if downside else np.nan,
        "Max drawdown":  dd.min(),
        "Calmar":        cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "% pos months":  (r > 0).mean(),
        "Worst month":   r.min(),
    }


def vol_target(r: pd.Series, target=TARGET_VOL, window=VOL_WINDOW, cap=LEV_CAP) -> pd.Series:
    """Scale each month's return by leverage set from TRAILING vol (lagged one
    month to avoid look-ahead), capped at `cap`."""
    roll_vol = r.rolling(window).std() * np.sqrt(12)
    lev = (target / roll_vol).clip(upper=cap).shift(1)     # decision uses info to t-1
    return (lev * r).dropna()


def fmt_report(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k in ("CAGR", "Ann. vol", "Max drawdown", "% pos months", "Worst month"):
            out[k] = f"{v*100:6.1f}%"
        else:
            out[k] = f"{v:.2f}"
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    adj = load_adj()
    idx = adj.index
    rebal = month_end_dates(idx)

    mom = run_backtest(adj)[0]["net"]                       # momentum net monthly returns
    spy = load_spy(idx).reindex(rebal).ffill().pct_change().reindex(mom.index)
    vt = vol_target(mom)

    # --- 1. COST SENSITIVITY ---
    print("=== 1. Cost sensitivity (momentum net) ===")
    print(f"{'cost/side':>10} {'CAGR':>8} {'Sharpe':>8}")
    for c in (0.0, 0.0010, 0.0025, 0.0050):
        net = run_backtest(adj, cost=c)[0]["net"]
        rep = risk_report(net)
        print(f"{c*1e4:>7.0f}bps {rep['CAGR']*100:>7.1f}% {rep['Sharpe']:>8.2f}")
    print("  -> higher turnover strategies die fastest as costs rise.\n")

    # --- 2 & 3. RISK REPORT: SPY vs momentum vs vol-targeted ---
    print("=== 2/3. Risk report ===")
    table = pd.DataFrame({
        "SPY": fmt_report(risk_report(spy)),
        "Momentum (net)": fmt_report(risk_report(mom)),
        f"Momentum + vol-target {int(TARGET_VOL*100)}%": fmt_report(risk_report(vt)),
    }).T
    print(table.to_string())
    print("\n  Vol-targeting trades some raw return for a smoother ride "
          "(lower drawdown / higher Calmar); leverage cost is ignored here.")

    # --- charts ---
    eq = {"SPY": CAPITAL*(1+spy).cumprod(),
          "Momentum (net)": CAPITAL*(1+mom).cumprod(),
          "Momentum + vol-target": CAPITAL*(1+vt).cumprod()}
    plt.figure(figsize=(10, 6))
    for name, s in eq.items():
        plt.plot(s.index, s, label=name, lw=1.5)
    plt.yscale("log"); plt.legend(loc="upper left", fontsize=9)
    plt.title("Risk-managed momentum vs raw vs SPY (log)")
    plt.ylabel("Portfolio value ($, log)"); plt.grid(True, which="both", alpha=0.3)
    plt.savefig(OUT / "risk_equity.png", dpi=120, bbox_inches="tight")

    # underwater (drawdown) plot: raw vs vol-targeted
    plt.figure(figsize=(10, 4.5))
    for name, r in [("Momentum (net)", mom), ("Momentum + vol-target", vt)]:
        e = (1+r).cumprod(); dd = e/e.cummax()-1
        plt.plot(dd.index, dd*100, label=name, lw=1.3)
    plt.legend(loc="lower left", fontsize=9)
    plt.title("Drawdowns (underwater plot): does risk management help?")
    plt.ylabel("Drawdown (%)"); plt.grid(True, alpha=0.3)
    plt.savefig(OUT / "risk_drawdown.png", dpi=120, bbox_inches="tight")

    pd.DataFrame(eq).to_csv(OUT / "risk_equity_curves.csv")
    print(f"\nSaved -> {OUT}/risk_equity.png")
    print(f"      -> {OUT}/risk_drawdown.png")
    print(f"      -> {OUT}/risk_equity_curves.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
