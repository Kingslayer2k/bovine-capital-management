# Bovine Capital Management — WInS 2026 Analysis

Code and results behind Bovine Capital Management's final report for the 2026 Wharton Global Youth Investment Competition (WInS). The report recommends a strategy for our client, Laura Gao, who wants to fund ten years of $50,000 operating payments (2033–2042) for an artists' residency in Taiwan, plus a flexible contribution toward the facility itself.

Every number below can be regenerated from public data with the scripts in `src/`.

## What the report claims, and where each number comes from

| Claim in the report | Value | Script |
|---|---|---|
| Operating reserve needed in 2033 (3.5% Treasury ladder, 5% cushion) | $452,000 | `funding.py` |
| Annual return needed for the reserve plus a ~$155k facility | 5.4% | `funding.py` |
| January 2031 checkpoint (grows to $452k at 3.5%) | $422,000 | `funding.py` |
| Extra reserve needed per 0.5-point drop in Treasury yields | about $9,000–10,000 | `funding.py` |
| Historical tests, 2014–2021 (6 sectors × 8 years) | 48 | `backtest.py` |
| Top quartile less volatile than bottom quartile | 44 of 48 (92%) | `backtest.py` |
| Top quartile had smaller maximum drawdowns | 37 of 48 (77%) | `backtest.py` |
| Top quartile earned more return per unit of risk | 35 of 48 (73%) | `backtest.py` |
| Annualized return, top vs. bottom quartile | 17.8% vs. 18.0% | `backtest.py` |
| Higher Growth weight raised top-quartile volatility | 5 of 6 sectors | `weight_sensitivity.py` |
| Portfolio volatility vs. weighted average of holdings | 14.2% vs. 25.1% | `diversification.py` |
| S&P 500 volatility, same 60 months | 15.6% | `diversification.py` |
| Beta vs. S&P 500 | 0.85 | `diversification.py` |
| Average correlation between our stocks | 0.27 | `diversification.py` |
| AI-linked holdings: share of capital vs. share of risk | 24.9% vs. 40.0% | `diversification.py` |
| AI-linked holdings' own volatility vs. our other stocks | 36% vs. 26% | `diversification.py` |
| Technology: share of capital vs. share of risk | 26.5% vs. 41.9% | `diversification.py` |
| VTIP: share of capital vs. share of risk | 10.8% vs. 1.3% | `diversification.py` |
| Gold's average correlation with our stocks | 0.07 | `diversification.py` |
| Chance the calibrated taper funds the $452k reserve | 91.8% (report: 91.7%) | `monte_carlo.py` |
| Median facility contribution, calibrated taper | $155,000 | `monte_carlo.py` |
| Facility left after a 30% stock drop in 2032: calibrated / original IPS / 60-40 | $121k / $53k / $44k | `monte_carlo.py` |
| Bear / base / bull (25th / 50th / 75th percentile) facility | $76k / $155k / $244k | `monte_carlo.py` |
| Chance of at least $100k / $150k for the facility | 67.6% / 51.5% | `monte_carlo.py` |

Small differences from the report (a few tenths of a point, or about $1,000) come from random sampling in the Monte Carlo simulation; see *Limitations*.

## Repository layout

```
data/universe.csv            537 companies screened across six sectors (ticker, industry, sector)
src/funding.py               reserve, required returns, yield sensitivity, 2031 checkpoint
src/monte_carlo.py           200,000-path simulation of the taper and the alternatives
src/fetch_data.py            downloads SEC filings and Yahoo Finance prices into data/raw/
src/screener.py              point-in-time rebuild of our quantitative screen
src/backtest.py              2014–2021 historical test of the screen
src/weight_sensitivity.py    how each sector's Growth weight changes the results
src/diversification.py       covariance matrix, correlations and risk shares of the final portfolio
results/                     CSV output of every script
```

## How to run it

```bash
pip install -r requirements.txt

python src/funding.py
python src/monte_carlo.py
python src/diversification.py

# Historical test: download the data once (the SEC asks for a contact email)
export SEC_USER_AGENT="Your Name your.email@example.com"
python src/fetch_data.py
python src/backtest.py
python src/weight_sensitivity.py
```

## Methods

**Screener (Birth phase).** Each raw metric is converted to a 0–10 percentile score, `10 × (rank − 1) / (n − 1)`, so metrics in different units can be combined and a single outlier cannot dominate. Price metrics are ranked against the whole sample; accounting metrics are ranked within each company's industry (or its sector if the industry has fewer than 10 companies with data).

- *Growth:* 3-year revenue CAGR (40%), recent revenue growth (30%), 3-year change in operating margin (30%). Financials use median 3-year return on equity in place of margin change.
- *Stability:* volatility, the average of 1- and 5-year annualized volatility (20%); expected shortfall, the average of the worst 5% of daily returns over 5 years (15%); 5-year maximum drawdown (25%); operating-margin variability (20%); worst 5-year free-cash-flow margin (20%). Financials use capital strength and return-on-equity measures, REITs use operating cash flow instead of free cash flow, and clean energy uses the worst operating margin instead of margin variability.
- *Composite:* `w × Growth + (1 − w) × Stability`, with Growth weights of 62.5% (technology), 60% (clean energy), 50% (financials, data-center REITs, communications) and 25% (consumer staples).

**Historical test.** On April 30 of each year from 2014 to 2021, `screener.py` rebuilds every score using only SEC filings that had been filed by that date and prices through that date. Companies in each sector are split into quartiles and followed for five years. This avoids hindsight: no score uses information that was not available when it was calculated.

**Risk decomposition.** Portfolio volatility is `σp = √(wᵀΣw)`, where `w` is the vector of portfolio weights and `Σ` the annualized covariance matrix of monthly returns. Each holding's share of risk is `wᵢ(Σw)ᵢ / σp²` (Maillard et al., 2010). The shares sum to 100%, so a holding that is volatile *and* moves with the rest of the portfolio carries more risk than its dollar weight.

**Monte Carlo.** Stocks return 7.5% a year with 17% volatility (J.P. Morgan Asset Management, 2026); defensive assets return 4% with 5% volatility. Annual returns are independent and normally distributed, the portfolio is rebalanced each January to the plan's stock weight, and fees and taxes are excluded. $300,000 is invested in January 2027 and $150,000 added in January 2028.

## Limitations

- **Survivorship.** The company list comes from our 2026 screens, so the historical test only includes companies that still exist. Companies that failed or were acquired are missing; because those tend to be riskier, this most likely understates how much lower the top quartile's risk was.
- **Missing companies.** Seven tickers have no SEC filing history under their current identifier (DOMO, KVUE, PSKY, QRVO, RAMP, WBD, WEAV) and are not scored.
- **Simulation assumptions.** Normal, independent annual returns understate the chance of a crash, which is why the report also tests a 30% stock decline in 2032. Results move by about ±0.2 percentage points between random seeds.
- **Original IPS taper.** `monte_carlo.py` models the original IPS pace as a straight line from 86% stocks in 2027 to 60% by 2031. Replace these weights with the IPS's exact year-by-year figures if they differ.
- **Forecasts are not facts.** Return and yield assumptions come from published long-term forecasts and will be wrong in some years. The report's recommendations include checkpoints (January 2031 and 2033) for that reason.

## Sources

Baur, D. G., & Lucey, B. M. (2010). Is gold a hedge or a safe haven? An analysis of stocks, bonds and gold. *The Financial Review, 45*(2), 217–229. https://doi.org/10.1111/j.1540-6288.2010.00244.x

J.P. Morgan Asset Management. (2026, October 19). *J.P. Morgan releases 2027 long-term capital market assumptions projecting 7.0% return for 60/40 portfolio over 10-15 years* [Press release]. https://am.jpmorgan.com/us/en/asset-management/institutional/about-us/media/press-releases/jp-morgan-releases-2027-long-term-capital-market-assumptions/

Maillard, S., Roncalli, T., & Teïletche, J. (2010). The properties of equally weighted risk contribution portfolios. *The Journal of Portfolio Management, 36*(4), 60–70.

U.S. Securities and Exchange Commission. (2026). *EDGAR XBRL company facts* [Data set]. https://data.sec.gov/api/xbrl/companyfacts/

Vanguard. (2025). *Vanguard economic and market outlook for 2026: AI exuberance: Economic upside, stock market downside*. https://corporate.vanguard.com/content/dam/corp/research/pdf/isg_vemo_2026.pdf

Yahoo Finance. (2026). *Historical prices* [Data set]. https://finance.yahoo.com

## AI use

The team used Claude (Anthropic) to help write, debug and document the code in this repository. The team chose the methods, the screening criteria and the weights, and checked every result against the report.

## How to cite

Bovine Capital Management. (2026). *Bovine Capital Management WInS 2026 analysis* [Computer software]. GitHub. https://github.com/YOUR-USERNAME/bovine-capital-wins-2026
