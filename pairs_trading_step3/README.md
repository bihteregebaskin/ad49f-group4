# Group 4: Rival Pairs Trading (step 3: risk and cost layer)

AD 49F term project, step 3. Step 2 (data pipeline + first backtest) is delivered separately in `pairs_trading_step2.zip`.

**Data:** step 2 used the class snapshot of 15 November 2026 (prices to 13 November 2026). The instructor updated the class data on 20 December 2026, so step 3 uses that snapshot (prices to 18 December 2026). The step 2 rows below are re-run on the new data so all rows cover the same period.

## What is in here

| File | What it does |
|---|---|
| `pairs_backtest.py` | The strategy (same as step 2) with two new settings: `delay` (trade the next day) and `cost` (fee per buy or sell). With both at 0 it gives exactly the step 2 results |
| `run_step3.py` | 1-day delay, trading costs, volatility targeting, full risk report, crashes, two halves, charts |
| `checks_step3.py` | One delayed trade with costs redone by hand, every trade's daily profits add up, the delay is really 1 day, SPY growth recomputed from prices |
| `rivals_vs_any.py` | Question 1 of our proposal: rival pairs vs. the original method (any two stocks), same rules, same stock list. A new file; it does not change the other files |
| `results/step3/` | `risk_report.csv`, `crashes.csv`, `two_halves.csv`, `vol_target_leverage.csv`, `trades_main.csv`, `growth.png`, `drawdowns.png`, `checks_step3.txt`, `run_log.txt` |
| `results/rivals_vs_any/` | `rivals_vs_any.csv`, `crashes_rivals_vs_any.csv`, `run_log.txt` |
| `data/` | The 4 class data files the code reads (class snapshot of 20 Dec 2026), plus 2 class files cited in the weak spots (`removed_companies.csv`, `survivorship_comparison.csv`, identical in both snapshots), which the code does not use |

## How to run it

1. `pip install pandas numpy matplotlib`
2. `python run_step3.py` (a few minutes), then `python checks_step3.py`.
3. `python rivals_vs_any.py` (a few minutes).

## Settings (from Gatev, Goetzmann and Rouwenhorst, 2006, plus our changes)

- 12 months to pick pairs, 20 pairs, open at 2 standard deviations, close when prices cross.
- Our change: each pair is kept for 12 months (the paper used 6).
- Our twist: pairs must share a 4-digit SIC industry code and be different companies (different SEC CIK number).

## Step 3: risk and cost layer

We follow the instructor's `risk_cost_layer.py`: the same cost levels, the same volatility-targeting settings and the same risk measures.

- **Slippage (1-day delay):** the signal is only known after the market closes, so we trade at the next day's closing price.
- **Costs:** every buy or sell costs 0, 10, 25 or 50 basis points (1 bp = 0.01%). Main case: 10 bps, the instructor's own default. One pair trade = 4 transactions, so 10 bps = 0.40% per pair trade.
- **Position sizing:** volatility targeting with the instructor's settings (aim for 12% a year, using the past 12 months known up to last month, at most 2x). First 12 months use 1x because there is no history yet. Borrowing cost of the extra exposure is ignored, as in the instructor's code.
- **Money:** long $1 + short $1 needs no money of its own, so our cash earns the risk-free rate. Step 3 reports total return = cash rate + pairs profit.
- Measures are on monthly returns, like the instructor's code. Step 2 averaged daily returns, so SPY's "return above cash" differs between the two steps.

Period: December 2005 to 18 December 2026.

| | CAGR | Above cash per year | Volatility | Sharpe | Max drawdown | Beta to SPY |
|---|---|---|---|---|---|---|
| Step 2 settings (same-day, no costs) | 2.13% | +0.36% | 2.75% | 0.14 | -7.98% | 0.01 |
| 1-day delay, no costs | 1.86% | +0.09% | 2.67% | 0.04 | -8.04% | 0.02 |
| **1-day delay, 10 bps (main)** | **1.14%** | **-0.62%** | **2.65%** | **-0.24** | **-12.28%** | **0.02** |
| 1-day delay, 25 bps | 0.06% | -1.68% | 2.63% | -0.66 | -22.52% | 0.03 |
| 1-day delay, 50 bps | -1.70% | -3.45% | 2.62% | -1.36 | -38.76% | 0.03 |
| Main + volatility targeting | 0.45% | -1.20% | 5.14% | -0.24 | -27.75% | 0.05 |
| SPY buy-and-hold | 10.73% | +9.56% | 14.96% | 0.64 | -50.78% | 1.00 |

Full table with Sortino, Calmar, % positive months, worst month and trade counts: `results/step3/risk_report.csv`.

What it shows:

- The 1-day delay alone cuts the average trade from +0.20% to +0.06%. A 0.40% cost per trade is bigger than that, so after costs the main case loses 0.62% a year compared with cash (average trade -0.34%).
- Volatility targeting does not help. The strategy moves so little (2.65% a year) that reaching 12% would need about 4.5x, so it sits at the 2x cap in 95% of months. That doubles the losses as well.
- Market crashes (SPY's fall from its peak to its bottom in each window, `crashes.csv`):

| Crash | SPY | Pairs, main case |
|---|---|---|
| 2008 financial crisis (9 Oct 2007 to 9 Mar 2009) | -55.2% | -1.4% |
| COVID crash (19 Feb to 23 Mar 2020) | -33.7% | +3.9% |
| 2022 sell-off (3 Jan to 12 Oct 2022) | -24.5% | +1.4% |

- Two halves, same rules (`two_halves.csv`): main case +0.33% a year above cash in Dec 2005 to Dec 2015, -1.49% in Jan 2016 to Dec 2026.

## Question 1: rivals vs. any two stocks (`rivals_vs_any.py`)

Rival pairs did not beat the original method. Same rules, same stock list, only the pair picking differs.

| Method | Settings | Above cash per year | Sharpe | Avg trade |
|---|---|---|---|---|
| Rivals | same day, no costs | +0.36% | 0.14 | +0.20% |
| Any two stocks | same day, no costs | +0.89% | 0.29 | +0.43% |
| Rivals | 1-day delay, 10 bps | -0.62% | -0.24 | -0.34% |
| Any two stocks | 1-day delay, 10 bps | -0.27% | -0.09 | -0.12% |

38.86% of the pairs picked by the any-stock method were in the same industry anyway.

## Known weak spots

- Today's S&P 500 list only (survivorship bias). 367 companies left the index between July 2005 and August 2026 and almost none of them are in our data (`removed_companies.csv`). The 19 tickers that do appear are there only because the company later came back into the index (like AMD or First Solar) or because a different company uses the same ticker today (like T or DOW). The instructor's test found this makes simple buy-only strategies look 6 to 7.5 points a year better (`survivorship_comparison.csv`). For our buy-one/short-one strategy the size is unknown, but it most likely makes results look better than reality. Free data cannot fix this (`survivorship_bias.py`), so read our results as a best case, not an expectation.
- Today's SIC codes, not historical ones.
- 15 of the 514 stocks have no industry code in the class file, so they are left out of both methods.
- The cash-rate file ends 30 Oct 2026; the last known rate is reused for the final weeks.
- Costs are a flat fee per trade. Short-selling fees and borrowing costs are not included, so real costs would be higher.
