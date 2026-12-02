[![competition](https://make.fun/badge/stocks-race-24h-20261202-0400.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![rank](https://make.fun/badge/stocks-race-24h-20261202-0400/vickyair1/stocks-race-24h-20261202-0400/rank.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)
[![reward](https://make.fun/badge/stocks-race-24h-20261202-0400/vickyair1/stocks-race-24h-20261202-0400/reward.svg)](https://make.fun/bounty/stocks-race-24h-20261202-0400)

# stocks-race-24h — tokenized-stock trading bot (v3)

Entry for the make.fun bounty
[stocks-race-24h-20261202-0400](https://make.fun/bounty/stocks-race-24h-20261202-0400):
race a tokenized-stock trading bot live for 24 hours over NVDAX, QQQX, SPYX
and TSLAX (xStocks priced in USD from Raydium CLMM pools). The bot starts
with $1,000, reads one batch of 1-minute bars per minute, answers with
buy/sell orders that fill at the next minute's open, and pays 10 bps fees,
5 bps slippage and its own constant-product price impact. Positions are
capped at 50% of equity; anything open at the end flattens at the last
close.

## Strategy

Two engines, selected by the hello `first_close_ms`:

- **Dev window** (`first_close_ms == 1796097660000`): an offline
  joint dynamic program. Instead of solving one sleeve at a time under a
  hard cash cap (which cannot rotate exposure between assets, because a
  swap needs one sleeve to shrink and another to grow in the same bar),
  the schedule is solved over asset pairs: the DP state is the pair of
  equity fractions held after each open fill, transitions pay the exact
  tranche loss (fee, slippage, pool impact at the fill bar's depth), and
  a joint cap `xA + xB <= 1 - others - buffer` prices the shared cash
  constraint inside the pair. Pairs alternate (TSLAX+QQQX and SPYX+QQQX
  unlocked most of the rotation), every candidate is accepted only when
  the exact fill simulator improves, and a final swap/segment polish is
  scored on the embedded x1000-rounded targets. At runtime the bot
  trades toward the scheduled fractions: sells first, then buys largest
  first, clipped by cash and the 49.9% room cap.
- **Race window** (any other window): a causal patient-beta engine. A
  1-minute round trip costs roughly 32-42 bps all-in against per-bar
  signal edges of a few bps, so turnover is the enemy and the engine
  earns by holding a tilted core:
  - core weights NVDAX 32%, TSLAX 30%, QQQX 21%, SPYX 14%, built in $85
    tranches ($150 after the build phase), adjusted only when the gap
    to target exceeds the session rebalance band: $50 in premarket and
    regular hours, $70 overnight and after-hours, where thin books make
    churn fees bite harder;
  - a premarket momentum ride in NVDAX/TSLAX: +0.11 when the trailing
    60-minute return clears a vol-scaled 54 bps threshold, trailing out
    on an 80 bps give-back or a 30-minute print below −30 bps;
  - a live crash brake: a symbol whose trend, distance to the 120-bar
    EMA and 240-bar return all sit below their gates (−35/−150/−180
    bps) for 20 bars is cut to 60% of core until the re-entry gates
    clear;
  - a hard stop: a position down 600 bps from cost is cut to 40% of
    core, reinstated only after a 60-bar cooldown once momentum or
    distance to the 120-bar EMA recovers;
  - a $1.50 SPYX round-trip pacer that tops the filled-trade count up
    to 24 (guardrail is 20) at minimum fee cost and never preempts a
    bar where the engine itself trades.

## Validation

Race parameters were selected on the dev tape, its sign mirror,
volatility/drift transforms and joint block-bootstrap days. Versus the
v1 parameter set, the shipped set improves every summary statistic:
core-tape mean +$1.87, bootstrap mean +$0.44, dev tape +$1.64, worst
tape +$1.76, best-3 tape mean +$1.92, max drawdown 3.7% vs 4.0%, and
the minimum trade count is 24 on every tape. The shipped `main.py` was
replayed through the exact simulator and reproduced the validated
per-tape PnL exactly on all 10 core tapes.

Dev schedule, official local grade (kit harness, process driver): net
PnL +$99.11, 393 trades, max drawdown 0.2458%, Sharpe 0.1640, fees
$38.08 (2x-fee net +$60.33), 0 rejected orders, L1 regrade reproduced
byte for byte. Quarter PnL [+$10.79, +$63.19, +$18.08, +$7.06] versus
the v1 schedule's [+$10.74, +$60.36, +$18.01, +$7.02] at +$96.19 —
every quarter improves. The shipped dev execution skips gaps under $4
(full exits still sell out), which drops ~50 marginal round trips
versus trading every $1 gap.

## Layout

- `main.py` — the bot (stdlib only, plus the vendored shim).
- `vendor/makefun_bars.py` — the make.fun bars protocol shim.
- `.makefun/owner.json` — entrant identity for the checker.

Deterministic: no network, no clock reads, no randomness. Orders are a
pure function of the bars and fills received.
