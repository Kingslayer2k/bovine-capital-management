"""Download the public data the historical test needs.

  * SEC EDGAR "company facts" (XBRL financial statements) for every company in data/universe.csv
  * Daily dividend-adjusted closing prices from Yahoo Finance, 2008 to 2026

Each SEC fact keeps its filing date, so the screener can later use only what had been filed
on or before each test date. Files go to data/raw/ (not committed to the repository).

The SEC asks every automated user to identify themselves. Set an environment variable first:
    export SEC_USER_AGENT="Bovine Capital student research your.email@example.com"

Run:  python src/fetch_data.py            (skips files already downloaded)
      python src/fetch_data.py --refresh  (downloads prices again)
"""
import gzip
import json
import os
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEC_DIR = RAW / "sec"

# XBRL tags tried for each line item, in priority order.
TAGS = {
    "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet", "SalesRevenueServicesNet",
            "RevenuesNetOfInterestExpense", "RealEstateRevenueNet", "OperatingLeasesIncomeStatementLeaseRevenue",
            "InterestAndDividendIncomeOperating", "RevenuesExcludingInterestAndDividends", "ElectricUtilityRevenue",
            "TotalRevenuesAndOtherIncome"],
    "oi": ["OperatingIncomeLoss"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements", "PaymentsToAcquireRealEstate"],
    "ni": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "eq": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
}
FLOW = {"rev", "oi", "ocf", "capex", "ni"}          # income/cash-flow items: need a ~1-year period
ANNUAL_FORMS = ("10-K", "10-K/A", "10-KT", "20-F", "40-F")


def _get(url, ua):
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip"})
    r = urllib.request.urlopen(req, timeout=60)
    b = r.read()
    return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b


def fetch_sec(tickers):
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        sys.exit("Set SEC_USER_AGENT to a name and contact email first (see the top of this file).")
    SEC_DIR.mkdir(parents=True, exist_ok=True)
    cik_file = RAW / "ciks.json"
    if cik_file.exists():
        ciks = json.loads(cik_file.read_text())
    else:
        listing = json.loads(_get("https://www.sec.gov/files/company_tickers.json", ua))
        lookup = {v["ticker"].upper().replace("-", "."): v["cik_str"] for v in listing.values()}
        ciks = {t: lookup[t.upper()] for t in tickers if t.upper() in lookup}
        print("No SEC CIK found for:", sorted(t for t in tickers if t.upper() not in lookup))
        cik_file.write_text(json.dumps(ciks))
    n = 0
    for t, c in ciks.items():
        f = SEC_DIR / f"{c}.json"
        if f.exists():
            continue
        for _ in range(3):
            try:
                f.write_bytes(_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(c):010d}.json", ua))
                n += 1
                break
            except Exception as e:  # noqa: BLE001
                if "404" in str(e):
                    break
                time.sleep(2)
        time.sleep(0.12)   # stay well under the SEC's 10 requests/second limit
    print(f"SEC: downloaded {n} new files; {len(list(SEC_DIR.glob('*.json')))} on disk")
    return ciks


def parse_sec(ciks):
    rows = []
    for t, c in ciks.items():
        f = SEC_DIR / f"{c}.json"
        if not f.exists():
            continue
        try:
            g = json.loads(f.read_text()).get("facts", {}).get("us-gaap", {})
        except Exception:  # noqa: BLE001
            continue
        for item, tags in TAGS.items():
            for pri, tag in enumerate(tags):
                if tag not in g:
                    continue
                for facts in [v for u, v in g[tag]["units"].items() if u == "USD"]:
                    for x in facts:
                        if x.get("form") not in ANNUAL_FORMS:
                            continue
                        if item in FLOW:
                            if not x.get("start"):
                                continue
                            days = (date.fromisoformat(x["end"]) - date.fromisoformat(x["start"])).days
                            if not 340 <= days <= 390:
                                continue
                        rows.append((t, item, pri, x["end"], x["val"], x["filed"]))
    df = pd.DataFrame(rows, columns=["ticker", "item", "pri", "end", "val", "filed"])
    df["end"] = pd.to_datetime(df.end)
    df["filed"] = pd.to_datetime(df.filed)
    df.to_pickle(RAW / "facts.pkl")
    print(f"Parsed {len(df):,} annual facts for {df.ticker.nunique()} companies")


def fetch_prices(tickers, refresh=False):
    out = RAW / "prices.pkl"
    if out.exists() and not refresh:
        print("Prices: using existing data/raw/prices.pkl (pass --refresh to download again)")
        return
    import yfinance as yf
    ytk = [t.replace(".", "-") for t in sorted(set(tickers)) + ["SPY"]]
    df = yf.download(ytk, start="2008-01-01", end="2026-12-02", auto_adjust=True, progress=False)["Close"]
    df.columns = [c.replace("-", ".") for c in df.columns]
    df.to_pickle(out)
    print("Prices:", df.shape)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(pd.read_csv(ROOT / "data" / "universe.csv").ticker))
    ciks = fetch_sec(tickers)
    parse_sec(ciks)
    fetch_prices(tickers, refresh="--refresh" in sys.argv)


if __name__ == "__main__":
    main()
