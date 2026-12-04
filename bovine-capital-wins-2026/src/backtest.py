"""Historical (out-of-sample) test of the screener, 2014-2021.

Every April 30 from 2014 to 2021 the screener is rebuilt with only the data available that day
(see screener.py). In each of the six sectors, companies are split into quartiles by composite
score, and each quartile is tracked for the next five years. 6 sectors x 8 years = 48 tests.

For each test we compare the top and bottom quartiles on:
  * volatility over the next five years (average of annualized daily volatility)
  * maximum drawdown over the next five years (average of each stock's worst peak-to-trough fall)
  * return per unit of risk (median of annualized return / volatility)
  * annualized return (equal-weighted)

Run:  python src/fetch_data.py   (once)
      python src/backtest.py     (about 10-20 minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screener  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
YEARS = range(2014, 2022)


def forward(px, ticker, D, years=5):
    """Total return, max drawdown and annualized daily volatility over the `years` after D."""
    s = px[ticker].dropna()
    D = pd.Timestamp(D)
    end = D + pd.DateOffset(years=years)
    s0 = s[s.index <= D]
    if s0.empty or (D - s0.index[-1]).days > 10:
        return np.nan, np.nan, np.nan
    path = s[(s.index >= s0.index[-1]) & (s.index <= end)]
    total = s[s.index <= end].iloc[-1] / s0.iloc[-1] - 1
    mdd = (1 - path / path.cummax()).max()
    vol = s[(s.index > D) & (s.index <= end)].pct_change().std() * np.sqrt(252)
    return total, mdd, vol


def run_scores():
    px = screener.prices()
    rows = []
    for yr in YEARS:
        D = f"{yr}-04-30"
        sc = screener.score(D)
        for t, r in sc.iterrows():
            tot, mdd, vol = forward(px, t, D)
            rows.append(dict(year=yr, ticker=t, sector=r.sector, growth=r.growth, stability=r.stability,
                             composite=r.composite, fwd_total_return=tot, fwd_max_drawdown=mdd, fwd_volatility=vol))
        print(f"{yr}: scored {len(sc)} companies", flush=True)
    R = pd.DataFrame(rows).dropna(subset=["fwd_total_return"])
    R["fwd_annual_return"] = (1 + R.fwd_total_return) ** 0.2 - 1
    return R


def quartile_tests(R, score_col="composite"):
    ann = lambda x: (1 + x) ** 0.2 - 1  # noqa: E731
    rows, tops, bots = [], [], []
    for (yr, sec), g in R.groupby(["year", "sector"]):
        if len(g) < 8:
            continue
        g = g.sort_values(score_col, ascending=False)
        q = int(np.ceil(len(g) / 4))
        T, B = g.head(q), g.tail(q)
        tops.append(T.assign(year=yr))
        bots.append(B.assign(year=yr))
        rows.append({
            "year_scored": yr, "held_through": f"April {yr + 5}", "sector": sec, "companies": len(g), "per_quartile": q,
            "top_return_pct": ann(T.fwd_total_return.mean()) * 100,
            "bottom_return_pct": ann(B.fwd_total_return.mean()) * 100,
            "top_volatility_pct": T.fwd_volatility.mean() * 100,
            "bottom_volatility_pct": B.fwd_volatility.mean() * 100,
            "top_max_drawdown_pct": T.fwd_max_drawdown.mean() * 100,
            "bottom_max_drawdown_pct": B.fwd_max_drawdown.mean() * 100,
            "top_return_per_risk": (T.fwd_annual_return / T.fwd_volatility).median(),
            "bottom_return_per_risk": (B.fwd_annual_return / B.fwd_volatility).median(),
            "top_tickers": ", ".join(T.index if T.index.name == "ticker" else T.ticker),
            "bottom_tickers": ", ".join(B.index if B.index.name == "ticker" else B.ticker),
        })
    Q = pd.DataFrame(rows)
    # Pooled return: all sectors' top (bottom) quartiles in a year, equal-weighted, averaged over the 8 years.
    T, B = pd.concat(tops), pd.concat(bots)
    pooled_top = np.mean([ann(g.fwd_total_return.mean()) for _, g in T.groupby("year")]) * 100
    pooled_bot = np.mean([ann(g.fwd_total_return.mean()) for _, g in B.groupby("year")]) * 100
    return Q, pooled_top, pooled_bot


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    R = run_scores()
    R.to_csv(out / "backtest_companies.csv", index=False)
    Q, top, bot = quartile_tests(R)
    Q.round(3).to_csv(out / "backtest_quartile_tests.csv", index=False)
    n = len(Q)
    vol = (Q.top_volatility_pct < Q.bottom_volatility_pct).sum()
    mdd = (Q.top_max_drawdown_pct < Q.bottom_max_drawdown_pct).sum()
    rpr = (Q.top_return_per_risk > Q.bottom_return_per_risk).sum()
    print(f"\n{n} tests (sector x year)")
    print(f"Top quartile less volatile:            {vol}/{n} ({vol / n:.0%})")
    print(f"Top quartile smaller max drawdown:     {mdd}/{n} ({mdd / n:.0%})")
    print(f"Top quartile more return per risk:     {rpr}/{n} ({rpr / n:.0%})")
    print(f"Annualized return, top vs bottom:      {top:.1f}% vs {bot:.1f}%")


if __name__ == "__main__":
    main()
