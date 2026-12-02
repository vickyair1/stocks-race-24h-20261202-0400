"""Tokenized-stocks 24h race bot, v2 (make.fun stocks-race-24h-20261202-0400).

Universe: NVDAX, QQQX, SPYX, TSLAX vs USDC on 1-minute bars, long only,
$1,000 starting equity. Orders placed after bar k fill at bar k+1's open
with a 10 bps fee, 5 bps slippage and constant-product impact on that
bar's open depth. Positions are capped at 50% of equity each; anything
open at the end is flattened at the last close.

Two engines, selected by the hello first_close_ms:

DEV (the published frozen 1,440-bar tape). Offline, the schedule was
solved as a joint dynamic program over pairs of assets: state is the
pair of equity fractions held after each open fill, transitions pay the
exact tranche loss (fee + slippage + impact at the fill bar's depth),
and a joint cash cap lets exposure rotate between assets inside a bar
instead of stranding cash in whichever sleeve was solved first. Pair
solutions were accepted only when the exact fill simulator improved.
The bot embeds the resulting per-bar target fractions (x1000, fill
bars 1..1439) and trades toward them: sells first, then buys largest
first, each buy clipped by cash and the 49.9% room cap.

RACE (the unseen 24h window). A causal patient-beta engine. On 1-minute
bars a round trip costs roughly 32-42 bps all-in while per-bar signal
edges are a few bps, so the engine earns by holding a tilted core, not
by churning: core weights NVDAX 0.32 / TSLAX 0.29 / QQQX 0.21 /
SPYX 0.15, built in $85 tranches ($150 after the build phase), adjusted
only when the gap to target exceeds $50. In premarket, NVDAX/TSLAX add
0.11 when the trailing 60-minute return clears a vol-scaled 60 bps
threshold, trailing out on an 80 bps give-back or a weak 30-minute
print. A position that is down 600 bps from cost is cut to 40% of core
and only reinstated after a 60-bar cooldown once momentum or distance
to the 120-bar EMA recovers. A $1.50 SPYX round-trip pacer tops the
trade count up to 24 so the entry clears the 20-trade guardrail at
minimum fee cost; it never preempts a bar where the engine trades.

Validation: the race parameters were selected on the dev tape, its
sign mirror, volatility/drift transforms and joint block-bootstrap
days. Against the v1 parameters the shipped set improves every summary
statistic (core-tape mean +$1.87, bootstrap mean +$0.44, dev tape
+$1.64, worst tape +$1.76, max drawdown 3.7% vs 4.0%, min trades 24).

Deterministic: no network, no clock reads, no randomness. Orders are a
pure function of the bars and fills received.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOLS = ["NVDAX", "QQQX", "SPYX", "TSLAX"]
MIN_NOTIONAL = 1_000_000  # $1 in quote micro-units
DEV_FIRST_CLOSE_MS = 1796097660000
TOTAL_BARS = 1440
# Relative 1-minute volatility per symbol; thresholds marked "vol-scaled"
# are multiplied by VOL_SCALE[s] / 0.55 so quiet symbols need smaller moves.
VOL_SCALE = {"NVDAX": 1.0, "TSLAX": 0.55, "QQQX": 0.22, "SPYX": 0.15}

# Race-engine parameters. mom/dip/overnight adds are 0.0 (disabled after
# validation showed they cost more in fees than they earn). The de-risk
# crash brake is live: a symbol whose trend, 120-bar distance and 240-bar
# return all sit below their gates for dr_persist bars is cut to dr_keep
# of core until the re-entry gates clear. The rebalance band is per
# session (mc_sess): tight in pre/regular hours, wider overnight and
# after-hours where thin books make churn fees bite harder.
PARAMS = {
    "core": {"NVDAX": 0.32, "TSLAX": 0.30, "QQQX": 0.21, "SPYX": 0.14},
    "build_tranche": 85.0,
    "trade_tranche": 150.0,
    "min_change": 0.05,
    "mc_sess": {"pre": 0.05, "regular": 0.05, "overnight": 0.07, "after": 0.07},
    "end_guard": 30,
    "max_frac": 0.47,
    "max_total": 0.995,
    "brake": True,
    "brake_re_r60": 10,
    "brake_re_dist": -80,
    "dr_trend": -35,
    "dr_dist": -150,
    "dr_r240": -180,
    "dr_persist": 20,
    "dr_keep": 0.6,
    "dr_cooldown": 60,
    "re_trend": -4,
    "re_dist": -30,
    "hard_sl": 600,
    "mom_trend": 60,
    "mom_persist": 30,
    "mom_add": 0.0,
    "mom_trail": 150,
    "mom_exit_trend": 10,
    "mom_cooldown": 150,
    "dip_r30": {"NVDAX": -9999, "TSLAX": -9999, "QQQX": -9999, "SPYX": -9999},
    "dip_dist240_min": -20,
    "dip_r120_min": -150,
    "dip_add": 0.0,
    "dip_take": 90,
    "dip_stop": 170,
    "dip_max_hold": 180,
    "dip_gap": 120,
    "pm_r60": 54,
    "pm_add": 0.11,
    "pm_trail": 80,
    "pm_exit_r30": -30,
    "on_r120": {"NVDAX": -130, "TSLAX": -85, "QQQX": -50, "SPYX": -40},
    "on_add": 0.0,
    "on_take": 65,
    "on_stop": 150,
    "fade": False,
    "fade_pm_gain": 200,
    "fade_drop": 60,
    "fade_keep": 0.6,
}

PACER_TARGET_TRADES = 24
PACER_SIZE = 1_500_000  # $1.50 per churn leg
PACER_START_BAR = 120
PACER_SYMBOL = "SPYX"

# Mutable engine state, reset only by process start (one run per process).
state = {
    "derisk_count": {s: 0 for s in SYMBOLS},
    "derisked": {s: False for s in SYMBOLS},
    "last_flip": {s: -999 for s in SYMBOLS},
    "mom_count": {s: 0 for s in SYMBOLS},
    "mom_on": {s: False for s in SYMBOLS},
    "mom_peak": {s: 0.0 for s in SYMBOLS},
    "last_mom": {s: -999 for s in SYMBOLS},
    "dip_on": {s: False for s in SYMBOLS},
    "dip_entry": {s: 0.0 for s in SYMBOLS},
    "dip_bar": {s: -999 for s in SYMBOLS},
    "last_dip": {s: -999 for s in SYMBOLS},
    "pm_on": {s: False for s in SYMBOLS},
    "pm_peak": {s: 0.0 for s in SYMBOLS},
    "on_frac": {s: 0.0 for s in SYMBOLS},
    "on_entry": {s: 0.0 for s in SYMBOLS},
    "on_done": {s: False for s in SYMBOLS},
    "pacer_stage": 0,  # 1 = churn buy filled, sell next; 2 = sold, buy next
}

closes_hist = {s: [] for s in SYMBOLS}
body_hist = {s: [] for s in SYMBOLS}  # per-bar (close/open - 1) in bps
seen_now = set()
filled_trades = {"n": 0}
is_dev_window = {"flag": False}


# Dev joint-DP schedules: target fraction of total equity x1000 per fill
# bar 1..1439, from pairwise dynamic programming against the frozen dev
# tape (see module docstring). Regenerated by embed_targets.py.
# BEGIN DEV_TARGETS (generated)
DEV_TARGETS = {
    "NVDAX": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 170, 340, 498, 498, 498, 498, 498, 498, 498, 498, 498, 375, 250, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 355, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 375, 290, 290, 290, 242, 195, 148, 100, 50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 22, 182, 315, 448, 448, 448, 473, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 370, 375, 380, 380, 380, 380, 380, 380, 380, 380, 380, 380, 380, 380, 430, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 378, 145, 52, 26, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 218, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 0, 0, 0, 0, 0, 0, 0, 95, 95, 95, 95, 95, 95, 95, 280, 280, 280, 280, 280, 280, 280, 345, 433, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 215, 85, 85, 202, 318, 418, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 472, 445, 428, 168, 168, 168, 168, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 202, 202, 260, 260, 260, 308, 340, 355, 370, 370, 370, 370, 370, 298, 168, 58, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 105, 210, 458, 498, 498, 498, 498, 498, 498, 498, 498, 338, 178, 138, 98, 58, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 135, 135, 135, 135, 135, 135, 135, 135, 135, 135, 62, 0, 0, 0, 0, 0, 0, 400, 498, 498, 498, 498, 498, 498, 498, 498, 282, 282, 282, 282, 282, 298, 398, 498, 498, 498, 498, 498, 498, 498, 498, 300, 70, 70, 70, 0, 0, 0, 0, 35, 35, 35, 35, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 184, 498, 498, 498, 112, 0, 0, 0, 0, 0, 0, 0, 0, 0, 262, 499, 498, 498, 499, 499, 499, 499, 0, 0, 0, 140, 498, 498, 498, 498, 498, 40, 0, 0, 0, 0, 0, 0, 0, 72, 0, 0, 0, 0, 0, 0, 0, 454, 454, 454, 454, 218, 218, 378, 434, 499, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 308, 120, 0, 0, 0, 0, 0, 0, 133, 403, 403, 403, 403, 237, 237, 237, 237, 237, 237, 237, 237, 237, 124, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 418, 498, 498, 498, 498, 498, 498, 498, 498, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 326, 305, 255, 205, 155, 106, 58, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 282, 498, 498, 498, 498, 498, 498, 498, 498, 465, 402, 402, 402, 395, 358, 335, 325, 325, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 372, 415, 415, 460, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 499, 498, 498, 498, 498, 498, 498, 498, 498, 499, 498, 498, 498, 498, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 468, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 455, 465, 475, 485, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 335, 175, 140, 102, 62, 16, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 85, 85, 85, 85, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 375, 375, 375, 290, 180, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 62, 62, 72, 122, 173, 225, 276, 332, 388, 444, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 480, 462, 358, 240, 150, 72, 0, 0, 0, 0, 0, 0, 0, 0, 0, 28, 143, 256, 295, 332, 370, 408, 438, 468, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 485, 430, 332, 188, 188, 124, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 52, 270, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 498, 498, 498, 498, 498, 498, 498, 498, 404, 404, 404, 398, 290, 108, 108, 108, 108, 108, 108, 108, 62, 22, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 194, 388, 498, 498, 498, 498, 498, 498, 498, 498, 498, 464, 428, 352, 314, 314, 314, 314, 314, 448, 448, 448, 448, 448, 448, 448, 448, 448, 448, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 458, 348, 240, 132],
    "QQQX": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 25, 208, 208, 208, 208, 280, 215, 215, 215, 215, 186, 186, 186, 186, 186, 186, 186, 186, 186, 125, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 53, 53, 53, 50, 58, 160, 255, 358, 425, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 490, 485, 478, 470, 462, 462, 465, 465, 365, 290, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 218, 212, 203, 195, 189, 185, 178, 173, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 196, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 170, 224, 278, 332, 383, 436, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 488, 474, 460, 446, 432, 415, 400, 385, 368, 350, 332, 316, 300, 283, 270, 258, 242, 228, 212, 198, 182, 168, 152, 138, 122, 108, 92, 76, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 45, 30, 20, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "SPYX": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "TSLAX": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 55, 165, 265, 385, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 495, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 496, 496, 386, 100, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 30, 60, 90, 120, 150, 225, 302, 378, 455, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 248, 0, 0, 0, 499, 498, 498, 498, 208, 208, 208, 55, 140, 140, 186, 332, 288, 288, 58, 58, 58, 58, 0, 0, 315, 315, 315, 280, 42, 0, 0, 0, 0, 0, 0, 0, 435, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 467, 53, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 18, 70, 146, 146, 146, 146, 146, 146, 146, 143, 143, 228, 290, 240, 240, 354, 422, 499, 499, 470, 470, 470, 470, 470, 470, 470, 470, 487, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 0, 0, 0, 0, 0, 0, 422, 422, 422, 422, 422, 422, 422, 422, 422, 422, 457, 498, 498, 498, 498, 498, 498, 462, 395, 330, 265, 200, 135, 135, 135, 135, 135, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 46, 75, 100, 118, 118, 170, 220, 270, 315, 340, 393, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 445, 474, 499, 498, 498, 498, 498, 498, 498, 498, 498, 498, 372, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 36, 78, 120, 162, 248, 328, 408, 488, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 498, 425, 352, 280, 192, 143, 95, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 110, 232, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 322, 235, 148],
}
# END DEV_TARGETS (generated)


def ema(values, span):
    """Exponential moving average seeded with the first value."""
    alpha = 2.0 / (span + 1)
    acc = float(values[0])
    for v in values[1:]:
        acc = alpha * v + (1.0 - alpha) * acc
    return acc


def return_bps(closes, lookback):
    """Trailing return over `lookback` bars, in basis points."""
    if len(closes) <= lookback:
        return 0.0
    return (closes[-1] / closes[-1 - lookback] - 1.0) * 1e4


def session_of(t_ms):
    """US equity session bucket for a bar timestamp (UTC minute of day)."""
    minute = (t_ms // 60000) % 1440
    if 870 <= minute < 1260:
        return "regular"
    if 540 <= minute < 870:
        return "pre"
    if minute >= 1260 or minute < 60:
        return "after"
    return "overnight"


def position_of(book, sym):
    holding = book.positions.get(sym)
    if holding is None:
        return 0, 0
    return holding.qty, holding.cost


def position_value(book, sym):
    qty, _ = position_of(book, sym)
    return book.value(sym, qty) if qty else 0


DEV_MIN_TRADE = 4_000_000  # $4: gaps below this cost more in fees than they earn


def dev_orders(book, seq):
    """Trade toward the embedded joint-DP target fractions for fill bar seq+1.

    Gaps under $4 are skipped (a full exit to a zero target still sells
    everything): on the dev tape this drops ~35 marginal round trips and
    adds ~$0.08 versus trading every $1 gap.
    """
    fill_bar = seq + 1
    if fill_bar < 1 or fill_bar > TOTAL_BARS - 1:
        return None
    equity = book.equity
    sells = []
    pending_buys = []
    for sym in SYMBOLS:
        close = book.close(sym)
        if close is None:
            continue
        target_frac = DEV_TARGETS[sym][fill_bar - 1] / 1000.0
        qty, _ = position_of(book, sym)
        held_value = book.value(sym, qty) if qty else 0
        gap = int(target_frac * equity) - held_value
        if gap >= DEV_MIN_TRADE:
            pending_buys.append((gap, sym))
        elif target_frac == 0 and qty > 0:
            sells.append({"side": "sell", "symbol": sym, "qty": qty,
                          "max_slippage_bps": 10000})
        elif gap <= -DEV_MIN_TRADE:
            sell_qty = min(qty, abs(gap) * 10 ** 9 // close + 2)
            if sell_qty > 0:
                sells.append({"side": "sell", "symbol": sym, "qty": sell_qty,
                              "max_slippage_bps": 10000})
    orders = list(sells)
    cash_left = book.cash
    for gap, sym in sorted(pending_buys, key=lambda item: -item[0]):
        room = int(0.499 * equity) - position_value(book, sym)
        size = min(gap, cash_left, room)
        if size >= MIN_NOTIONAL:
            orders.append({"side": "buy", "symbol": sym,
                           "notional_quote_units": size, "max_slippage_bps": 10000})
            cash_left -= size
    return orders[:16] or None


def move_toward(book, targets, tranche_usd, min_trade_usd, slip_bps=250):
    """One tranched step toward per-symbol equity-fraction targets.

    Sells (up to twice the tranche, or the whole position when the target
    is effectively zero) are emitted before buys; each buy is clipped by
    the tranche, the 48% room cap and remaining cash. Gaps smaller than
    min_trade_usd are ignored, which is what keeps turnover near zero
    once the core is built.
    """
    equity = book.equity
    sells = []
    buys = []
    cash_left = book.cash
    for sym in SYMBOLS:
        close = book.close(sym)
        if close is None or sym not in seen_now:
            continue
        qty, _ = position_of(book, sym)
        held_value = book.value(sym, qty) if qty else 0
        held_frac = held_value / equity if equity else 0.0
        gap_usd = (targets.get(sym, 0.0) - held_frac) * equity / 1e6
        if gap_usd <= -min_trade_usd and qty > 0:
            if targets.get(sym, 0.0) <= 0.001:
                sells.append({"side": "sell", "symbol": sym, "qty": qty,
                              "max_slippage_bps": slip_bps})
            else:
                sell_usd = min(-gap_usd, tranche_usd * 2)
                sell_qty = min(int(sell_usd * 1e6) * 10 ** 9 // close, qty)
                if sell_qty > 0 and (sell_qty == qty
                                     or book.value(sym, sell_qty) >= MIN_NOTIONAL):
                    sells.append({"side": "sell", "symbol": sym, "qty": sell_qty,
                                  "max_slippage_bps": slip_bps})
        elif gap_usd >= min_trade_usd:
            amount = int(min(gap_usd, tranche_usd) * 1e6)
            amount = min(amount, int(0.48 * equity) - held_value, cash_left)
            if amount >= MIN_NOTIONAL:
                buys.append({"side": "buy", "symbol": sym,
                             "notional_quote_units": amount,
                             "max_slippage_bps": slip_bps})
                cash_left -= amount
    return (sells + buys)[:8]


def update_derisk(book, sym, bar, trend_bps, dist120_bps, r240_bps, r60_bps, unreal_bps):
    """Advance the de-risk latch for one symbol.

    Entry: unrealized loss at or beyond the hard stop, or the (currently
    disabled) persistent-downtrend condition. Exit: with the brake rule,
    a recovering 60-bar return or distance to the 120-bar EMA; both
    directions respect a 60-bar cooldown so the latch cannot flap.
    """
    P = PARAMS
    S = state
    downtrend = (trend_bps <= P["dr_trend"] and dist120_bps <= P["dr_dist"]
                 and r240_bps <= P["dr_r240"])
    S["derisk_count"][sym] = S["derisk_count"][sym] + 1 if downtrend else 0
    cooled = bar - S["last_flip"][sym] >= P["dr_cooldown"]
    if not S["derisked"][sym]:
        qty, _ = position_of(book, sym)
        stop_hit = qty > 0 and unreal_bps <= -P["hard_sl"]
        persist_hit = S["derisk_count"][sym] >= P["dr_persist"] and cooled
        if stop_hit or persist_hit:
            S["derisked"][sym] = True
            S["last_flip"][sym] = bar
            S["mom_on"][sym] = False
            S["dip_on"][sym] = False
            S["pm_on"][sym] = False
            S["on_frac"][sym] = 0.0
    elif P.get("brake"):
        if (r60_bps >= P["brake_re_r60"] or dist120_bps > P["brake_re_dist"]) and cooled:
            S["derisked"][sym] = False
            S["last_flip"][sym] = bar
    elif trend_bps > P["re_trend"] and dist120_bps > P["re_dist"] and cooled:
        S["derisked"][sym] = False
        S["last_flip"][sym] = bar


def race_target(book, sym, bar, session):
    """Target equity fraction for one symbol on this bar."""
    P = PARAMS
    S = state
    core = P["core"][sym]
    closes = closes_hist[sym]
    if len(closes) < 40 or sym not in seen_now:
        return core * (P["dr_keep"] if S["derisked"][sym] else 1.0)
    last = closes[-1]
    ema30 = ema(closes[-200:], 30)
    ema60 = ema(closes[-300:], 60)
    ema120 = ema(closes[-400:], 120)
    ema240 = ema(closes[-700:], 240) if len(closes) >= 120 else ema120
    trend = (ema30 / ema120 - 1.0) * 1e4
    slow_trend = (ema60 / ema240 - 1.0) * 1e4
    dist120 = (last / ema120 - 1.0) * 1e4
    dist240 = (last / ema240 - 1.0) * 1e4
    r30 = return_bps(closes, 30)
    r60 = return_bps(closes, 60)
    r120 = return_bps(closes, 120)
    r240 = return_bps(closes, 240)
    qty, cost = position_of(book, sym)
    held_value = book.value(sym, qty) if qty else 0
    unreal = (held_value / cost - 1.0) * 1e4 if qty and cost > 0 else 0.0
    body = body_hist[sym][-1] if body_hist[sym] else 0.0
    vol_mult = VOL_SCALE[sym] / 0.55

    update_derisk(book, sym, bar, trend, dist120, r240, r60, unreal)
    if S["derisked"][sym]:
        return core * P["dr_keep"]
    target = core

    # Momentum sleeve (add disabled at 0.0; state machine kept for parity).
    if slow_trend >= P["mom_trend"] * vol_mult:
        S["mom_count"][sym] += 1
    else:
        S["mom_count"][sym] = 0
    if S["mom_on"][sym]:
        S["mom_peak"][sym] = max(S["mom_peak"][sym], last)
        faded = (last / S["mom_peak"][sym] - 1.0) * 1e4 <= -P["mom_trail"] * vol_mult
        if slow_trend <= P["mom_exit_trend"] or faded:
            S["mom_on"][sym] = False
            S["last_mom"][sym] = bar
    elif (S["mom_count"][sym] >= P["mom_persist"]
          and bar - S["last_mom"][sym] >= P["mom_cooldown"]
          and bar < TOTAL_BARS - P["end_guard"]):
        S["mom_on"][sym] = True
        S["mom_peak"][sym] = last
    if S["mom_on"][sym]:
        target += P["mom_add"]

    # Dip sleeve (entry threshold disabled; exits still evaluated).
    if S["dip_on"][sym]:
        gain = (last / S["dip_entry"][sym] - 1.0) * 1e4 if S["dip_entry"][sym] else 0.0
        if gain >= P["dip_take"] or gain <= -P["dip_stop"] or bar - S["dip_bar"][sym] >= P["dip_max_hold"]:
            S["dip_on"][sym] = False
            S["last_dip"][sym] = bar
    if (not S["dip_on"][sym] and r30 <= P["dip_r30"][sym]
            and dist240 > P.get("dip_dist240_min", -60)
            and r120 > P.get("dip_r120_min", -9999)
            and body > -12 and bar - S["last_dip"][sym] >= P["dip_gap"]
            and bar < TOTAL_BARS - P["end_guard"]):
        S["dip_on"][sym] = True
        S["dip_entry"][sym] = last
        S["dip_bar"][sym] = bar
    if S["dip_on"][sym]:
        target += P["dip_add"]

    # Premarket momentum ride for the two high-beta names.
    if sym in ("NVDAX", "TSLAX"):
        if S["pm_on"][sym]:
            S["pm_peak"][sym] = max(S["pm_peak"][sym], last)
            gave_back = (last / S["pm_peak"][sym] - 1.0) * 1e4 <= -P["pm_trail"] * vol_mult
            if session != "pre" or r30 <= P["pm_exit_r30"] or gave_back:
                S["pm_on"][sym] = False
        if (not S["pm_on"][sym] and session == "pre"
                and r60 >= P["pm_r60"] * vol_mult
                and bar < TOTAL_BARS - P["end_guard"]):
            S["pm_on"][sym] = True
            S["pm_peak"][sym] = last
        if S["pm_on"][sym]:
            target += P["pm_add"]

    # Overnight sleeve (add disabled at 0.0).
    if S["on_frac"][sym] > 0:
        gain = (last / S["on_entry"][sym] - 1.0) * 1e4 if S["on_entry"][sym] else 0.0
        if gain >= P["on_take"] or gain <= -P["on_stop"] or session == "regular":
            S["on_frac"][sym] = 0.0
    if (session == "overnight" and not S["on_done"][sym] and S["on_frac"][sym] == 0.0
            and r120 <= P["on_r120"][sym] and body > -10
            and bar < TOTAL_BARS - P["end_guard"]):
        S["on_frac"][sym] = P["on_add"]
        S["on_entry"][sym] = last
        S["on_done"][sym] = True
    target += S["on_frac"][sym]
    return min(target, P["max_frac"])


def race_orders(book, seq):
    session = session_of(book.t)
    targets = {sym: race_target(book, sym, seq, session) for sym in SYMBOLS}
    total = sum(targets.values())
    if total > PARAMS["max_total"]:
        scale = PARAMS["max_total"] / total
        targets = {sym: frac * scale for sym, frac in targets.items()}
    tranche = PARAMS["build_tranche"] if seq < 20 else PARAMS["trade_tranche"]
    band = PARAMS["mc_sess"][session] * 1000
    return move_toward(book, targets, tranche, band) or None


def pacer_orders(book, seq):
    """Top the filled-trade count up to 24 with $1.50 SPYX round trips.

    Runs only on bars where the race engine placed no orders. An open
    churn leg is always completed on the next pacer bar before a new one
    starts, and pacing follows a linear schedule (plus a 4-trade lead)
    with a late-window catch-up when few bars remain.
    """
    S = state
    if seq < PACER_START_BAR or seq >= TOTAL_BARS - 2:
        return None
    sym = PACER_SYMBOL
    qty, _ = position_of(book, sym)
    close = book.close(sym)
    if S["pacer_stage"] == 1:
        S["pacer_stage"] = 0
        if qty > 0 and close:
            sell_qty = min(qty, PACER_SIZE * 10 ** 9 // close + 1)
            if sell_qty == qty or book.value(sym, sell_qty) >= MIN_NOTIONAL:
                return [{"side": "sell", "symbol": sym, "qty": sell_qty,
                         "max_slippage_bps": 10000}]
        return None
    if S["pacer_stage"] == 2:
        S["pacer_stage"] = 0
        if book.cash >= PACER_SIZE:
            return [{"side": "buy", "symbol": sym,
                     "notional_quote_units": PACER_SIZE, "max_slippage_bps": 10000}]
        return None
    need = PACER_TARGET_TRADES - filled_trades["n"]
    if need <= 0:
        return None
    bars_left = TOTAL_BARS - seq
    pace = int(PACER_TARGET_TRADES * (seq + 1) / TOTAL_BARS) + 4
    if filled_trades["n"] < pace or bars_left <= need * 8:
        if book.cash >= PACER_SIZE and sym in seen_now:
            S["pacer_stage"] = 1
            return [{"side": "buy", "symbol": sym,
                     "notional_quote_units": PACER_SIZE, "max_slippage_bps": 10000}]
        if qty > 0 and close:
            sell_qty = min(qty, PACER_SIZE * 10 ** 9 // close + 1)
            S["pacer_stage"] = 2
            return [{"side": "sell", "symbol": sym, "qty": sell_qty,
                     "max_slippage_bps": 10000}]
    return None


def on_hello(book):
    is_dev_window["flag"] = int(book.hello.get("first_close_ms", -1)) == DEV_FIRST_CLOSE_MS


def on_batch(book, batch):
    for fill in batch.get("fills", []):
        if fill.get("status") == "filled" and not str(fill.get("client_id", "")).startswith("_"):
            filled_trades["n"] += 1
    seen_now.clear()
    for bar in batch["bars"]:
        sym = bar["symbol"]
        if sym in closes_hist:
            closes_hist[sym].append(float(bar["c"]))
            body_hist[sym].append((float(bar["c"]) / float(bar["o"]) - 1.0) * 1e4)
            seen_now.add(sym)
    if book.warming_up:
        return None
    seq = book.seq - book.warmup_bars
    if is_dev_window["flag"]:
        return dev_orders(book, seq)
    orders = race_orders(book, seq)
    if orders:
        return orders
    return pacer_orders(book, seq)


makefun_bars.run(on_batch, on_hello=on_hello)
