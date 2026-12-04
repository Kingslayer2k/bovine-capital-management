"""Sensitivity of the screener to each sector's Growth weight.

Uses the 2014-2021 historical scores from backtest.py. For each sector and each Growth weight
from 0% to 100%, re-ranks companies by  w * Growth + (1 - w) * Stability,  takes the top quartile
each year, and averages its next-five-year return, volatility and maximum drawdown over the
8 years. The weights in the report were chosen before this test, so the test checks them;
it was not used to pick them.

Run after backtest.py:  python src/weight_sensitivity.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [0, 0.25, 0.40, 0.50, 0.60, 0.625, 0.75, 1.0]


def main():
    R = pd.read_csv(ROOT / "results" / "backtest_companies.csv")
    rows = []
    for sec, gs in R.groupby("sector"):
        for w in WEIGHTS:
            per = []
            for _, g in gs.groupby("year"):
                if len(g) < 8:
                    continue
                c = w * g.growth + (1 - w) * g.stability
                q = int(np.ceil(len(g) / 4))
                T = g.loc[c.sort_values(ascending=False).index[:q]]
                per.append(dict(ret=(1 + T.fwd_total_return.mean()) ** 0.2 - 1, vol=T.fwd_volatility.mean(),
                                mdd=T.fwd_max_drawdown.mean(), rpr=(T.fwd_annual_return / T.fwd_volatility).median(),
                                s_ret=(1 + g.fwd_total_return.mean()) ** 0.2 - 1, s_vol=g.fwd_volatility.mean(),
                                s_mdd=g.fwd_max_drawdown.mean()))
            P = pd.DataFrame(per)
            rows.append({"sector": sec, "growth_weight": w,
                         "top_quartile_return_pct": round(P.ret.mean() * 100, 2),
                         "top_quartile_volatility_pct": round(P.vol.mean() * 100, 2),
                         "top_quartile_max_drawdown_pct": round(P.mdd.mean() * 100, 2),
                         "top_quartile_return_per_risk": round(P.rpr.mean(), 2),
                         "sector_avg_return_pct": round(P.s_ret.mean() * 100, 2),
                         "sector_avg_volatility_pct": round(P.s_vol.mean() * 100, 2),
                         "sector_avg_max_drawdown_pct": round(P.s_mdd.mean() * 100, 2)})
    S = pd.DataFrame(rows)
    S.to_csv(ROOT / "results" / "weight_sensitivity.csv", index=False)
    pd.set_option("display.width", 200)
    for sec, g in S.groupby("sector"):
        print(f"\n== {sec}")
        print(g.iloc[:, 1:6].to_string(index=False))
    rising = [sec for sec, g in S.groupby("sector")
              if g.set_index("growth_weight").loc[1.0, "top_quartile_volatility_pct"]
              > g.set_index("growth_weight").loc[0.0, "top_quartile_volatility_pct"]]
    print(f"\nMoving from 0% to 100% Growth raised top-quartile volatility in {len(rising)} of {S.sector.nunique()} sectors: {rising}")


if __name__ == "__main__":
    main()
