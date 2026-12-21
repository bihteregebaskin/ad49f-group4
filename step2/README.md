# Group 4: Rival Pairs Trading (step 2: data pipeline + first backtest)

## What is in here

| File | What it does |
|---|---|
| `pairs_backtest.py` | The strategy: picks rival pairs, opens and closes trades, computes results |
| `run_step2.py` | Loads the class data, runs the strategy and the SPY buy-and-hold benchmark |
| `checks_code.py` | Checks the code is right: one trade redone by hand, and a test that the code never looks at future prices |
| `results/summary_step2.csv` | Strategy vs. SPY |
| `results/trades.csv` | Every trade (9,138): pair, open date, close date, what we bought and shorted, return |
| `results/checks_code.txt` | Output of the code checks |
| `data/` | The 4 class data files the code reads, plus 2 class files cited in the weak spots (`removed_companies.csv`, `survivorship_comparison.csv`), which the code does not use |

## How to run it

The 4 class data files we use are already in `data/`: `adj_close_matrix.csv`, `company_metadata.csv`, `factors.csv`, `etf_adj_close_matrix.csv`.

1. `pip install pandas numpy`
2. `python run_step2.py` (about 1 minute), then `python checks_code.py`.

## Settings (from Gatev, Goetzmann and Rouwenhorst, 2006, plus our changes)

- 12 months to pick pairs, 20 pairs, open at 2 standard deviations, close when prices cross.
- Our change: each pair is kept for 12 months (the paper used 6). Chosen for business reasons before testing: companies report 4 times a year, and it matches the 12-month picking period.
- Our twist: pairs must share a 4-digit SIC industry code and be different companies (different SEC CIK number).
- No trading costs in this first backtest.

## First backtest (December 2005 to November 2026, no costs)

| | Return above cash, per year | Growth of $1 |
|---|---|---|
| Rival pairs | +0.36% | $1.07 |
| SPY buy-and-hold | +10.50% | $6.12 |

9,138 trades, 64.65% of them made money, average +0.20% per trade.

## Known weak spots

- No costs yet, so these results look better than reality.
- Today's S&P 500 list only (survivorship bias). 367 companies left the index between July 2005 and August 2026 and almost none of them are in our data (`removed_companies.csv`). The 19 tickers that do appear are there only because the company later came back into the index (like AMD or First Solar) or because a different company uses the same ticker today (like T or DOW). The instructor's test found this makes simple buy-only strategies look 6 to 7.5 points a year better (`survivorship_comparison.csv`). For our buy-one/short-one strategy the size is unknown, but it most likely makes results look better than reality. Free data cannot fix this (`survivorship_bias.py`), so read our results as a best case, not an expectation.
- Today's SIC codes, not historical ones.
- 13 of the 512 stocks have no industry code in the class file, so they are left out.
- The cash-rate file ends 30 Sep 2026; the last known rate is reused for the final weeks.
