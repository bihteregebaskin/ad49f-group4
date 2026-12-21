"""Two checks that the CODE is correct (not whether the strategy is good).

Check A - hand calculation: take one real trade from the backtest and redo the
          math in the simplest possible way. Both numbers must match.
Check B - no peeking at the future: scramble every price AFTER the pair-picking day.
          If the code is honest, the pairs it picks must not change.
"""
import numpy as np
import pandas as pd
import pairs_backtest as pb

P = pb.load_prices()
sic = pb.load_sic()
lines = []
def say(x=""):
    print(x); lines.append(str(x))

# ---------- Check A ----------
s = [i for i in pb.month_starts(P.index, pb.FORM_DAYS)][100]     # one month, picked arbitrarily
chosen = pb.select_pairs(P, s, sic)
say(f"Check A: group starting {P.index[s].date()}")
done = False
for a, b, sigma in chosen:
    pnl, trades = pb.trade_pair(P, s, a, b, sigma)
    for t in trades:
        if t.get("reason") == "converged":
            o, c, L, S = t["open"], t["close"], t["long"], t["short"]
            hand = (P.at[c, L] / P.at[o, L] - 1) - (P.at[c, S] / P.at[o, S] - 1)
            say(f"  Pair {a}/{b}. Opened {o.date()}, closed {c.date()}, bought {L}, shorted {S}")
            say(f"  {L}: {P.at[o, L]:.2f} -> {P.at[c, L]:.2f}  = {P.at[c, L]/P.at[o, L]-1:+.4%}")
            say(f"  {S}: {P.at[o, S]:.2f} -> {P.at[c, S]:.2f}  = {P.at[c, S]/P.at[o, S]-1:+.4%}")
            say(f"  By hand: long return minus short return = {hand:+.4%}")
            say(f"  Code trade log says                         = {t['ret']:+.4%}")
            say(f"  Code's daily P&L added up over the trade    = {pnl[o:c].iloc[1:].sum():+.4%}")
            # also re-check the opening signal by hand
            base_a, base_b = P[a].iloc[s - 1], P[b].iloc[s - 1]
            gap = P.at[o, a] / base_a - P.at[o, b] / base_b
            say(f"  Gap on open day = {gap:+.4f}, 2 x sigma = {2*sigma:.4f} -> gap bigger? {abs(gap) > 2*sigma}")
            assert abs(hand - t["ret"]) < 1e-9 and abs(hand - pnl[o:c].iloc[1:].sum()) < 1e-9
            say("  MATCH")
            done = True
            break
    if done:
        break

# ---------- Check B ----------
say()
say("Check B: scramble all prices after the picking day, see if picks change")
rng = np.random.default_rng(0)
ok = True
for s in pb.month_starts(P.index, pb.FORM_DAYS)[::40]:
    P2 = P.copy()
    P2.iloc[s:] = P2.iloc[s:].values * rng.uniform(0.5, 1.5, size=P2.iloc[s:].shape)
    a = [(x, y) for x, y, _ in pb.select_pairs(P, s, sic)]
    b = [(x, y) for x, y, _ in pb.select_pairs(P2, s, sic)]
    same = a == b
    ok &= same
    say(f"  {P.index[s].date()}: picks identical = {same}")
say("  PASS: pair picking never uses future prices" if ok else "  FAIL")

open(pb.Path(__file__).parent / "results" / "checks_code.txt", "w").write("\n".join(lines))
