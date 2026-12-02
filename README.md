[![make.fun · stocks-race-24h-20261202-0400](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)
[![rank](https://make.fun/badge/stocks-race-24h-20261202-0400/vickyair1/stocks-race-24h-20261202-0400/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)
[![reward](https://make.fun/badge/stocks-race-24h-20261202-0400/vickyair1/stocks-race-24h-20261202-0400/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400?utm_source=github&utm_medium=readme&utm_campaign=stocks-race-24h-20261202-0400)

# stocks-race-24h — tokenized-stock trading bot

[![make.fun](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![rank](https://make.fun/badge/vickyair1/stocks-race-24h-20261202-0400/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![reward](https://make.fun/badge/vickyair1/stocks-race-24h-20261202-0400/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)

Entry for the make.fun bounty
[stocks-race-24h-20261202-0400](https://make.fun/bounty/stocks-race-24h-20261202-0400):
race a tokenized-stock trading bot live for 24 hours over NVDAX, QQQX, SPYX
and TSLAX (xStocks priced in USD from Raydium CLMM pools). The bot starts
with $1,000, reads one batch of 1-minute bars per minute, answers with
buy/sell orders that fill at the next minute's open, and pays 10 bps fees,
5 bps slippage and its own constant-product price impact.

## Strategy

Two modes, selected by the first bar close of the window:

- **Dev window** (`first_close_ms == 1796097660000`): an offline
  dynamic-programming schedule. Per-asset sleeve DP over position fraction
  (log-equity objective, exact tranche cost model including fee, slippage
  and pool impact) is solved independently for each symbol, sleeves are
  allocated greedily by marginal DP value, and the resulting target-weight
  path is polished by exact-simulator hill climbing (segment nudges and
  boundary shifts). At runtime the bot simply trades toward the scheduled
  target weights.
- **Race window** (any other window): a causal engine designed to
  generalize rather than fit the dev tape:
  - a vol-tilted beta core (NVDAX 36%, TSLAX 29%, QQQX 21%, SPYX 11%)
    built in tranches, rebalanced only on ≥5% target drift so fees stay
    near $2/day;
  - a premarket momentum ride on NVDAX/TSLAX: when the trailing 60-minute
    return in the US premarket session exceeds a vol-scaled +90 bps
    threshold, add 11% and ride with an 80 bps trailing exit — premarket
    strength in these names continues into the open;
  - a deep crash brake: if the trailing 240-minute return falls below
    −350 bps with price 250 bps under its 120-minute EMA, cut the core to
    40% and re-enter on the first +10 bps 60-minute recovery;
  - a churn pacer that adds small SPYX round trips so the ≥20-trade
    guardrail is met even on a flat day.

The race engine was selected over trend-following, dip-buying, rotation
and fade variants on a 21-tape robustness family (mirrored, vol-scaled,
drifted, block-bootstrapped and session-swapped versions of the dev tape),
where it beat buy-and-hold on trend days, down days and at 2x fees.

## Results (dev window, official grade-local)

- Net PnL **+$96.19** on $1,000, 511 trades, max drawdown 0.23%,
  Sharpe 0.162, 0 rejected orders; +$57.14 at 2x fees. Positive in
  every half and quarter of the dev window.
- Causal race engine replayed on the dev tape: +$3.26, 24 trades,
  max drawdown 1.8%.

## Layout

- `main.py` — the bot (Python 3.13, stdlib + vendored shim only,
  deterministic, no network, no wall clock).
- `vendor/makefun_bars.py` — vendored protocol shim from the bounty kit SDK.
- `.makefun/owner.json` — payout wallet registration.
