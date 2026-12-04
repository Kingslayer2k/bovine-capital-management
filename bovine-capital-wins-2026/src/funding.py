"""Operating reserve, required returns, and the 2031 checkpoint.

Reproduces the funding math in the report:
  * the $452,000 operating reserve (annuity-due at a 3.5% Treasury yield, plus a 5% cushion)
  * the minimum annual return needed for each facility goal
  * how the reserve changes if Treasury yields differ from 3.5%
  * the January 2031 checkpoint value

Run:  python src/funding.py
"""
from pathlib import Path

import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
PAYMENT = 50_000          # paid at the start of each year, 2033-2042
YEARS = 10
YIELD = 0.035             # assumed Treasury ladder yield
CUSHION = 0.05            # extra margin on top of the reserve
C2027, C2028 = 300_000, 150_000


def reserve(y=YIELD, cushion=CUSHION):
    """Present value at the start of 2033 of ten $50k payments, the first paid immediately."""
    annuity_due = PAYMENT * (1 - (1 + y) ** -YEARS) / y * (1 + y)
    return annuity_due, annuity_due * (1 + cushion)


def value_2033(r):
    """Portfolio value at the start of 2033: $300k compounds 6 years, $150k compounds 5."""
    return C2027 * (1 + r) ** 6 + C2028 * (1 + r) ** 5


def required_return(target):
    return brentq(lambda r: value_2033(r) - target, -0.5, 0.5)


def main():
    base, target = reserve()
    print(f"Annuity-due reserve at {YIELD:.1%}: ${base:,.0f}")
    print(f"With {CUSHION:.0%} cushion:            ${target:,.0f}  (report rounds to $452,000)\n")

    goals = {"Reserve only": 452_000, "Reserve + $50k facility": 502_000,
             "Reserve + ~$155k facility (median outcome)": 607_000, "Reserve + $200k facility": 652_000}
    rows = [{"goal": g, "target_2033": v, "required_return_pct": round(required_return(v) * 100, 2)} for g, v in goals.items()]
    t = pd.DataFrame(rows)
    print(t.to_string(index=False), "\n")

    ys = [0.025, 0.03, 0.035, 0.04, 0.045]
    s = pd.DataFrame([{"treasury_yield_pct": y * 100, "reserve_with_cushion": round(reserve(y)[1])} for y in ys])
    print("Reserve needed at different Treasury yields:")
    print(s.to_string(index=False), "\n")

    checkpoint = 452_000 / (1 + YIELD) ** 2
    print(f"January 2031 checkpoint: ${checkpoint:,.0f} grows to $452,000 by 2033 at {YIELD:.1%} "
          f"(report rounds to $422,000)")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    t.to_csv(out / "required_returns.csv", index=False)
    s.to_csv(out / "reserve_by_yield.csv", index=False)


if __name__ == "__main__":
    main()
