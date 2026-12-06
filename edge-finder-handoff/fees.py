"""fee model for both venues + the after-fee arb formulas. everything is in dollars per contract unless it says total.

    py fees.py        prints a table of fees and break-even gaps by price

sources (checked 2026-12-03):
  kalshi      taker = round_up(M x 0.07   x C x P x (1-P))     maker = round_up(M x 0.0175 x C x P x (1-P))
              KXNCAAMBGAME (college basketball game winner): M = 1, and this series DOES charge maker fees
              (api: /series/KXNCAAMBGAME -> fee_type quadratic_with_maker_fees, fee_multiplier 1).
              round_up = up to the next cent on the whole order, so small orders pay more per contract.
  polymarket  taker = C x feeRate x p x (1-p), sports feeRate = 0.05. makers pay 0.
both curves peak at 50c and go to ~0 at 1c / 99c. settlement (holding to the result) costs nothing on either.
if either venue changes its rates, change the constants here and rerun; nothing else hard-codes a fee.
"""
import math
import numpy as np

# ---- DATED POLYMARKET FEES (added 2026-12-05) --------------------------------------------------------------
# Polymarket's college-basketball taker fee depends on WHEN THE MARKET WAS CREATED: fees only apply to markets
# created after each change, and older markets keep the rate they launched with. So a 2025 game was fee-free,
# even if it was traded in 2026. Sources: Polymarket announcement of the NCAAB fee pilot (taker 0.0175, exponent 1,
# for events created from 00:00 UTC on 2026-02-18), "Fee Structure V2" effective 2026-03-30 (sports 0.03), and
# Polymarket's current docs / the feeSchedule on live markets (sports 0.05). Formula is unchanged: fee = C*rate*p*(1-p).
# The 0.03 -> 0.05 switch date is NOT confirmed. It only matters for games created between 2026-03-30 and the date
# below, and college basketball has almost none (the season runs Nov-Apr). Verify before you rely on those rows.
PM_SPORTS_RATE_SCHEDULE = [
    ("1970-01-01", 0.0),      # no taker fees before the pilot
    ("2026-02-18", 0.0175),   # NCAAB + Serie A pilot (markets created from this date)
    ("2026-03-30", 0.03),     # Fee Structure V2, sports
    ("2026-10-01", 0.05),     # CONFIRM THIS DATE. Nov-2026 college basketball markets carry 0.05 (seen in Gamma feeSchedule)
]

KALSHI_TAKER, KALSHI_MAKER, KALSHI_MULT = 0.07, 0.0175, 1.0
PM_RATES = {"sports": 0.05, "crypto": 0.07, "finance": 0.04, "politics": 0.04, "economics": 0.05, "culture": 0.05,
            "weather": 0.05, "other": 0.05, "mentions": 0.04, "tech": 0.04, "geopolitics": 0.0, "combos": 0.05}

def pm_rate_for(created, category="sports"):
    """Polymarket taker rate for a market created at `created` (ISO string, datetime or unix seconds).
    Missing/unparseable -> today's flat rate from PM_RATES (the original behaviour)."""
    if category != "sports":
        return PM_RATES[category]
    try:
        import pandas as pd
        if created is None or created == "" or (isinstance(created, float) and math.isnan(created)):
            return PM_RATES["sports"]
        t = pd.Timestamp(created, unit="s", tz="UTC") if isinstance(created, (int, float, np.integer, np.floating)) \
            else pd.Timestamp(created)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except Exception:
        return PM_RATES["sports"]
    rate = PM_SPORTS_RATE_SCHEDULE[0][1]
    for start, r in PM_SPORTS_RATE_SCHEDULE:
        if t >= pd.Timestamp(start, tz="UTC"):
            rate = r
    return rate

def kalshi_fee(price, contracts=100, maker=False, mult=KALSHI_MULT):
    """TOTAL kalshi fee in dollars for one order, rounded up to the cent like the exchange does."""
    rate = KALSHI_MAKER if maker else KALSHI_TAKER
    return math.ceil(round(mult * rate * contracts * price * (1 - price) * 100, 9)) / 100

def polymarket_fee(price, shares=100, category="sports", maker=False, rate=None):
    """TOTAL polymarket fee in dollars for one order. makers pay nothing. rate=None -> flat PM_RATES[category];
    pass rate=pm_rate_for(market_created) for the dated fee."""
    r = PM_RATES[category] if rate is None else rate
    return 0.0 if maker else shares * r * price * (1 - price)

def kalshi_fee_per(price, contracts=100, maker=False, mult=KALSHI_MULT):
    """kalshi fee PER CONTRACT for an order of `contracts` (works on numpy arrays). includes the round-up."""
    rate = KALSHI_MAKER if maker else KALSHI_TAKER
    p = np.asarray(price, dtype=float)
    return np.ceil(np.round(mult * rate * contracts * p * (1 - p) * 100, 9)) / 100 / contracts

def polymarket_fee_per(price, category="sports", maker=False, rate=None):
    p = np.asarray(price, dtype=float)
    r = PM_RATES[category] if rate is None else rate
    return np.zeros_like(p) if maker else r * p * (1 - p)

def arb_net(yes_ask, no_ask, yes_venue="kalshi", contracts=100, category="sports"):
    """the textbook arb: buy YES on one venue and NO on the other, hold to settlement, one of them pays $1.
    returns profit PER CONTRACT after fees:  1 - yes_ask - no_ask - fee(yes leg) - fee(no leg).   > 0 means it survives."""
    if yes_venue == "kalshi":
        f = kalshi_fee_per(yes_ask, contracts) + polymarket_fee_per(no_ask, category)
    else:
        f = polymarket_fee_per(yes_ask, category) + kalshi_fee_per(no_ask, contracts)
    return 1 - np.asarray(yes_ask, dtype=float) - np.asarray(no_ask, dtype=float) - f

def gap_net(gap, kalshi_price, pm_price, contracts=100, category="sports"):
    """same thing in the gap scanner's terms. gap = how far polymarket's price is outside kalshi's quote (dollars),
    kalshi_price = the kalshi price you'd trade at (ask if pm is higher, bid if pm is lower), pm_price = polymarket's price.
    fee is symmetric in p, so buying NO at 1-p costs the same fee as YES at p.  returns (net, fees) per contract."""
    f = kalshi_fee_per(kalshi_price, contracts) + polymarket_fee_per(pm_price, category)
    return np.asarray(gap, dtype=float) - f, f

def breakeven_gap(price, contracts=100, category="sports"):
    """smallest gap (dollars) that covers both taker fees when both prices are near `price`."""
    return kalshi_fee_per(price, contracts) + polymarket_fee_per(price, category)

if __name__ == "__main__":
    print("fees per contract in cents, 100-contract taker order, college basketball\n")
    print(f"{'price':>6} {'kalshi':>8} {'polymkt':>8} {'both = break-even gap':>22}")
    for c in [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99]:
        p = c / 100
        print(f"{c:>5}c {kalshi_fee_per(p)*100:>8.2f} {polymarket_fee_per(p)*100:>8.2f} {breakeven_gap(p)*100:>22.2f}")
    print("\nexample: YES on kalshi at 54c + NO on polymarket at 43c ->", f"{float(arb_net(0.54, 0.43))*100:.2f}c per contract after fees (3.00c before)")
    print("1-contract order at 50c on kalshi pays", f"{kalshi_fee(0.5, 1)*100:.0f}c (round-up), vs {kalshi_fee_per(0.5, 100)*100:.2f}c each on 100")
