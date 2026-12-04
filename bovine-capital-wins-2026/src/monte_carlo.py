"""Monte Carlo simulation of Laura's portfolio, 2027-2033.

Compares the growth-to-stability taper with the original IPS pace and static mixes:
  * chance of reaching the $452,000 reserve by the start of 2033
  * median money left for the facility
  * money left for the facility if stocks fall 30% in 2032 (all other years at expected returns)
  * bear / base / bull outcomes and the odds behind the co-sponsor range

Assumptions (stated in the report): stocks 7.5% expected return and 17% volatility
(J.P. Morgan 2027 LTCMA U.S. large cap), defensive assets 4% and 5%, independent normal annual
returns, annual rebalancing, no fees or taxes. $300k invested January 2027, $150k added January 2028.

Results vary by about +/-0.2 percentage points from one random seed to another.

Run:  python src/monte_carlo.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
N_PATHS, SEED = 200_000, 0
STOCK_MU, STOCK_SD = 0.075, 0.17
DEF_MU, DEF_SD = 0.04, 0.05
RESERVE = 452_000

# Share of the portfolio in stocks during each year, 2027-2032.
PLANS = {
    "Calibrated taper": [0.86, 0.70, 0.55, 0.45, 0.30, 0.20],
    # Straight-line glide from 86% to 60% stocks by 2031. Replace with the exact
    # year-by-year weights from the IPS if they differ.
    "Original IPS taper": [0.86, 0.795, 0.73, 0.665, 0.60, 0.60],
    "Static 60/40": [0.60] * 6,
    "Static 86/14": [0.86] * 6,
}


def simulate(weights, stocks, defensive):
    v = np.full(stocks.shape[0], 300_000.0)
    for year in range(6):
        if year == 1:
            v = v + 150_000
        v = v * (1 + weights[year] * stocks[:, year] + (1 - weights[year]) * defensive[:, year])
    return v


def annual_return(value):
    return brentq(lambda r: 300_000 * (1 + r) ** 6 + 150_000 * (1 + r) ** 5 - value, -0.5, 0.5)


def main():
    rng = np.random.default_rng(SEED)
    stocks = rng.normal(STOCK_MU, STOCK_SD, (N_PATHS, 6))
    defensive = rng.normal(DEF_MU, DEF_SD, (N_PATHS, 6))
    crash_s = np.array([[STOCK_MU] * 5 + [-0.30]])
    crash_d = np.array([[DEF_MU] * 6])

    rows, values = [], {}
    for name, w in PLANS.items():
        v = simulate(w, stocks, defensive)
        values[name] = v
        rows.append({
            "plan": name,
            "chance_reserve_funded_pct": round(np.mean(v >= RESERVE) * 100, 1),
            "median_facility": int(round(np.median(v) - RESERVE, -3)),
            "facility_after_30pct_stock_drop_2032": int(round(simulate(w, crash_s, crash_d)[0] - RESERVE, -3)),
        })
    plans = pd.DataFrame(rows)
    print(plans.to_string(index=False), "\n")

    v = values["Calibrated taper"]
    fac = v - RESERVE
    scen = []
    for label, q in [("Bear (25th percentile)", 25), ("Base (50th percentile)", 50), ("Bull (75th percentile)", 75)]:
        val = np.percentile(v, q)
        scen.append({"scenario": label, "annual_return_pct": round(annual_return(val) * 100, 1),
                     "value_2033": int(round(val, -3)), "facility": int(round(val - RESERVE, -3))})
    scen = pd.DataFrame(scen)
    print(scen.to_string(index=False), "\n")

    odds = pd.DataFrame([{"facility_at_least": x, "chance_pct": round(np.mean(fac >= x) * 100, 1)}
                         for x in (50_000, 100_000, 150_000, 200_000)])
    print("Co-sponsor range odds (calibrated taper):")
    print(odds.to_string(index=False), "\n")

    # Vanguard's more cautious 4-5% U.S. equity forecast, same volatility and random draws.
    for mu in (0.04, 0.05):
        z = (stocks - STOCK_MU) + mu
        vg = simulate(PLANS["Calibrated taper"], z, defensive)
        print(f"Median facility if stocks return {mu:.0%} a year (Vanguard range): ${np.median(vg) - RESERVE:,.0f}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    plans.to_csv(out / "monte_carlo_plans.csv", index=False)
    scen.to_csv(out / "monte_carlo_scenarios.csv", index=False)
    odds.to_csv(out / "monte_carlo_cosponsor_odds.csv", index=False)


if __name__ == "__main__":
    main()
