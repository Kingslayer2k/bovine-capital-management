"""Diversification and concentration risk of the final WInS portfolio.

Uses 60 monthly dividend-adjusted returns (December 2021 - November 2026) to build the
covariance matrix of all holdings, then measures:
  * portfolio volatility, sqrt(w' S w), versus the weighted average of the holdings' own volatility
  * beta versus the S&P 500 and the S&P 500's own volatility over the same months
  * average correlations within and between groups of holdings
  * each holding's share of total portfolio risk, w_i (S w)_i / (w' S w); shares sum to 100%

The report's figures were first computed with Alpaca market data; Yahoo Finance prices give the
same monthly returns to within 0.04 percentage points, and the same results.

Run:  python src/diversification.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]

# Final WInS portfolio, as of the original $300,000 (amount, group). Cash ($648.70) is treated as riskless.
HOLDINGS = {
    "APH": (29985.06, "Technology"), "APPF": (14310.19, "Technology"), "AMD": (10320.53, "Technology"),
    "ADI": (9960.00, "Technology"), "AVGO": (7527.03, "Technology"), "FN": (7500.00, "Technology"),
    "MPWR": (7238.25, "Clean energy"), "AYI": (12034.62, "Clean energy"), "LYTS": (4560.15, "Clean energy"),
    "V": (12275.36, "Financials"), "MRSH": (12189.54, "Financials"), "MA": (11875.50, "Financials"),
    "ACGL": (11873.75, "Financials"), "JPM": (9951.30, "Financials"), "AXP": (6030.00, "Financials"),
    "COST": (14100.00, "Consumer staples"), "PG": (8961.00, "Consumer staples"), "KDP": (7115.03, "Consumer staples"),
    "CHD": (5469.52, "Consumer staples"), "EQIX": (11467.50, "Data-center REITs"), "DLR": (8041.00, "Data-center REITs"),
    "TMUS": (12080.88, "Communications"), "VTIP": (32303.60, "TIPS ETF"), "SPYM": (22567.41, "S&P 500 ETF"),
    "IAUM": (9614.08, "Gold"),
}
AI_LINKED = ["AMD", "AVGO", "APH", "FN", "EQIX", "DLR"]      # depend on AI infrastructure spending
NON_STOCK = {"VTIP", "SPYM", "IAUM"}


def load_returns():
    tickers = list(HOLDINGS) + ["SPY"]
    px = yf.download(tickers, start="2021-11-01", end="2026-12-01", interval="1mo", auto_adjust=True, progress=False)["Close"]
    px = px[(px.index >= "2021-11-01") & (px.index <= "2026-11-01")]
    return px.pct_change().dropna()


def main():
    R = load_returns()
    tick = list(HOLDINGS)
    w = np.array([HOLDINGS[t][0] for t in tick]) / 300_000
    X = R[tick]
    cov = X.cov() * 12                                 # annualized covariance matrix
    vol = np.sqrt(np.diag(cov))
    port_vol = float(np.sqrt(w @ cov.values @ w))
    risk_share = w * (cov.values @ w) / port_vol ** 2
    port = X.values @ w
    spy = R["SPY"].values
    beta = np.cov(port, spy)[0, 1] / np.var(spy, ddof=1)
    C = X.corr()
    corr_with_portfolio = np.array([np.corrcoef(X[t], port)[0, 1] for t in tick])

    stocks = [t for t in tick if t not in NON_STOCK]
    group = {t: HOLDINGS[t][1] for t in tick}
    ai_tech, ai_reit = [t for t in AI_LINKED if group[t] == "Technology"], [t for t in AI_LINKED if group[t] == "Data-center REITs"]

    def avg_corr(a, b):
        return float(np.mean([C.loc[x, y] for x in a for y in b if x != y]))

    other_cross = [C.loc[a, b] for a in stocks for b in stocks
                   if a != b and group[a] != group[b] and not (a in AI_LINKED and b in AI_LINKED)]
    i = {t: k for k, t in enumerate(tick)}

    def wavg(vals, names):
        k = [i[t] for t in names]
        return float(np.average(vals[k], weights=w[k]))

    others = [t for t in stocks if t not in AI_LINKED]
    print(f"Months of returns: {len(X)} ({X.index[0]:%b %Y} - {X.index[-1]:%b %Y})")
    print(f"Portfolio volatility:                   {port_vol:.1%}")
    print(f"Weighted average holding volatility:    {w @ vol:.1%}")
    print(f"Reduction from diversification:         {1 - port_vol / (w @ vol):.0%}  (ratio {(w @ vol) / port_vol:.2f})")
    print(f"S&P 500 volatility, same months:        {np.std(spy, ddof=1) * np.sqrt(12):.1%}")
    print(f"Beta vs. S&P 500:                       {beta:.2f}")
    print(f"Stocks + S&P 500 ETF share of capital:  {w[[i[t] for t in tick if t not in ('VTIP', 'IAUM')]].sum():.1%}\n")
    print(f"Average correlation, all stock pairs:   {avg_corr(stocks, stocks):.2f}")
    print(f"  within AI-linked holdings:            {avg_corr(AI_LINKED, AI_LINKED):.2f}")
    print(f"  AI hardware vs. data-center REITs:    {avg_corr(ai_tech, ai_reit):.2f}")
    print(f"  other pairs from different sectors:   {np.mean(other_cross):.2f}")
    print(f"  within financials:                    {avg_corr([t for t in stocks if group[t] == 'Financials'], [t for t in stocks if group[t] == 'Financials']):.2f}")
    print(f"  AI-linked vs. consumer staples:       {avg_corr(AI_LINKED, [t for t in stocks if group[t] == 'Consumer staples']):.2f}")
    print(f"  stocks vs. gold (IAUM):               {avg_corr(stocks, ['IAUM']):.2f}\n")
    print(f"AI-linked: own volatility {wavg(vol, AI_LINKED):.0%} vs. {wavg(vol, others):.0%} for other stocks; "
          f"correlation with portfolio {wavg(corr_with_portfolio, AI_LINKED):.2f} vs. {wavg(corr_with_portfolio, others):.2f}\n")

    by_holding = pd.DataFrame({"ticker": tick, "group": [group[t] for t in tick], "share_of_capital_pct": w * 100,
                               "share_of_risk_pct": risk_share * 100, "volatility_pct": vol * 100,
                               "corr_with_portfolio": corr_with_portfolio})
    groups = by_holding.groupby("group")[["share_of_capital_pct", "share_of_risk_pct"]].sum()
    groups.loc["AI-linked (6 holdings)"] = by_holding[by_holding.ticker.isin(AI_LINKED)][["share_of_capital_pct", "share_of_risk_pct"]].sum()
    groups = groups.sort_values("share_of_risk_pct", ascending=False).round(1)
    print(groups.to_string())

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    by_holding.round(2).to_csv(out / "risk_by_holding.csv", index=False)
    groups.to_csv(out / "risk_by_group.csv")
    cov.round(6).to_csv(out / "covariance_matrix.csv")
    C.round(3).to_csv(out / "correlation_matrix.csv")


if __name__ == "__main__":
    main()
