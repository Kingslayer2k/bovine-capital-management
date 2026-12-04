"""Point-in-time rebuild of the Birth (quantitative) screen.

score(date) ranks every company in data/universe.csv using only:
  * SEC financial statements that had been FILED on or before `date`
  * prices through `date`
so a historical test never uses information from the future.

Scoring, as described in the report:
  * Each raw metric becomes a 0-10 percentile score: 10 * (rank - 1) / (n - 1), ties averaged;
    metrics where lower is better are reversed.
  * Price metrics (volatility, expected shortfall, maximum drawdown) are ranked against all
    companies with prices; accounting metrics are ranked within the company's industry when it
    has at least 10 peers with data, otherwise within its sector.
  * Growth pillar: 3-year revenue CAGR 40%, recent revenue growth 30%, 3-year operating-margin
    change 30% (financials use median 3-year return on equity instead of margin change).
  * Stability pillar: volatility 20%, expected shortfall 15%, maximum drawdown 25%,
    operating-margin variability 20%, worst FCF margin 20%, with sector substitutions below.
  * Composite = w * Growth + (1 - w) * Stability, with w set per sector (GROWTH_WEIGHT).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

GROWTH_WEIGHT = {"Technology": 0.625, "Clean energy": 0.60, "Financials": 0.50,
                 "REITs": 0.50, "Communications": 0.50, "Staples": 0.25}
GROWTH = {"default": {"rev_cagr": 0.4, "rec_growth": 0.3, "opm_chg": 0.3},
          "Financials": {"rev_cagr": 0.4, "rec_growth": 0.3, "med_roe": 0.3}}
STABILITY = {
    "default": {"vol": 0.2, "es": 0.15, "mdd": 0.25, "opm_var": 0.2, "worst_fcf": 0.2},
    "Financials": {"vol": 0.2, "es": 0.15, "mdd": 0.2, "eq_assets": 0.15, "roe_setback": 0.15, "worst_roe": 0.15},
    "Clean energy": {"vol": 0.2, "es": 0.15, "mdd": 0.25, "worst_fcf": 0.2, "worst_opm": 0.2},
    "REITs": {"vol": 0.2, "es": 0.15, "mdd": 0.25, "opm_var": 0.2, "worst_ocf": 0.2},
}
LOWER_IS_BETTER = {"vol", "es", "mdd", "opm_var", "roe_setback"}
PRICE_METRICS = {"vol", "es", "mdd"}

_FACTS = _PX = _U = None


def _load():
    global _FACTS, _PX, _U
    if _FACTS is None:
        _FACTS = pd.read_pickle(RAW / "facts.pkl")
        _PX = pd.read_pickle(RAW / "prices.pkl").sort_index()
        _U = pd.read_csv(ROOT / "data" / "universe.csv")
    return _FACTS, _PX, _U


def prices():
    return _load()[1]


def _annual_table(facts, D):
    f = facts[facts.filed <= D]
    f = f.sort_values(["ticker", "item", "end", "pri", "filed"]).groupby(["ticker", "item", "end"]).last().reset_index()
    return f.sort_values("pri").groupby(["ticker", "item", "end"]).first().reset_index()


def company_metrics(D):
    facts, px, _ = _load()
    D = pd.Timestamp(D)
    piv = _annual_table(facts, D).pivot_table(index=["ticker", "end"], columns="item", values="val", aggfunc="first").reset_index()
    out = {}
    for t, g in piv.groupby("ticker"):
        g = g.sort_values("end")
        g = g[g.rev.notna()] if "rev" in g else g.iloc[0:0]
        if g.empty:
            continue
        latest = g.end.max()
        if (D - latest).days > 456:          # latest fiscal year ended more than ~15 months before D
            continue
        yrs = [latest]                        # walk back one fiscal year at a time
        for k in range(1, 6):
            c = g[(g.end - (latest - pd.DateOffset(years=k))).abs() <= pd.Timedelta(days=45)]
            yrs.append(c.end.iloc[0] if len(c) else None)
        gi = g.set_index("end")

        def v(item, k):
            e = yrs[k]
            if e is None or item not in gi or e not in gi.index:
                return np.nan
            x = gi.at[e, item]
            return float(x) if pd.notna(x) else np.nan

        m = {}
        R = [v("rev", k) for k in range(6)]
        if R[0] > 0 and R[3] > 0:
            m["rev_cagr"] = (R[0] / R[3]) ** (1 / 3) - 1
        if R[0] > 0 and R[1] > 0:
            m["rec_growth"] = R[0] / R[1] - 1
        opm = [v("oi", k) / R[k] if R[k] and R[k] > 0 else np.nan for k in range(5)]
        if not np.isnan(opm[0]) and not np.isnan(opm[3]):
            m["opm_chg"] = opm[0] - opm[3]
        o5 = [x for x in opm if not np.isnan(x)]
        if len(o5) >= 4:
            m["opm_var"] = np.std(o5, ddof=1)
            m["worst_opm"] = min(o5)
        fcf = [(v("ocf", k) - (v("capex", k) if not np.isnan(v("capex", k)) else 0)) / R[k]
               if R[k] and R[k] > 0 and not np.isnan(v("ocf", k)) else np.nan for k in range(5)]
        f5 = [x for x in fcf if not np.isnan(x)]
        if len(f5) >= 4:
            m["worst_fcf"] = min(f5)
        ocf = [v("ocf", k) / R[k] if R[k] and R[k] > 0 else np.nan for k in range(5)]
        c5 = [x for x in ocf if not np.isnan(x)]
        if len(c5) >= 4:
            m["worst_ocf"] = min(c5)
        EQ = [v("eq", k) for k in range(6)]
        NI = [v("ni", k) for k in range(5)]
        A0 = v("assets", 0)
        if A0 and A0 > 0 and not np.isnan(EQ[0]):
            m["eq_assets"] = EQ[0] / A0
        roe = []
        for k in range(5):
            avg = np.nanmean([EQ[k], EQ[k + 1]]) if not (np.isnan(EQ[k]) and np.isnan(EQ[k + 1])) else np.nan
            roe.append(NI[k] / avg if avg and avg > 0 and not np.isnan(NI[k]) else np.nan)
        r3 = [x for x in roe[:3] if not np.isnan(x)]
        if len(r3) >= 3:
            m["med_roe"] = float(np.median(r3))
        r5 = [x for x in roe if not np.isnan(x)]
        if len(r5) >= 4:
            m["worst_roe"] = min(r5)
            chron = [x for x in roe[::-1] if not np.isnan(x)]
            m["roe_setback"] = max([0] + [max(chron[:i]) - chron[i] for i in range(1, len(chron))])
        out[t] = m
    acct = pd.DataFrame.from_dict(out, orient="index")

    p = px.loc[:D].iloc[-1300:]
    pm = {}
    for t in p.columns:
        s = p[t].dropna()
        if len(s) < 252 or (D - s.index[-1]).days > 10:
            continue
        s5 = s[s.index > D - pd.DateOffset(years=5)]
        r5 = s5.pct_change().dropna()
        r1 = r5[r5.index > D - pd.DateOffset(years=1)]
        vol = 0.5 * r1.std() * np.sqrt(252) + 0.5 * r5.std() * np.sqrt(252)   # average of 1- and 5-year volatility
        n = int(np.ceil(0.05 * len(r5)))
        es = -np.sort(r5.values)[:n].mean()                                    # expected shortfall, worst 5% of days
        mdd = (1 - s5 / s5.cummax()).max()                                     # 5-year maximum drawdown
        pm[t] = {"vol": vol, "es": es, "mdd": mdd}
    return acct.join(pd.DataFrame.from_dict(pm, orient="index"), how="outer")


def percentile_score(x, lower_is_better):
    x = x.astype(float)
    valid = x.notna()
    rk = x[valid].rank(method="average")
    n = valid.sum()
    s = 10 * (rk - 1) / (n - 1) if n > 1 else rk * 0 + 5
    if lower_is_better:
        s = 10 - s
    return s.reindex(x.index)


def score(D, growth_weight=None):
    """Growth, Stability and composite scores for every ranked company on date D."""
    gw_by_sector = growth_weight or GROWTH_WEIGHT
    M = company_metrics(D)
    _, _, U = _load()
    u = U.drop_duplicates(["sector", "ticker"]).set_index("ticker")
    allpx = M[["vol", "es", "mdd"]].dropna()
    pscore = {k: percentile_score(allpx[k], True) for k in PRICE_METRICS}
    rows = []
    for sec, members in u.groupby("sector"):
        tk = [t for t in members.index if t in M.index]
        g = M.loc[tk].copy()
        drop = set()                                   # count each issuer once (drop second share classes)
        for a, b in members.same_issuer.dropna().items():
            if isinstance(b, str) and b in tk and a in tk and a not in drop:
                drop.add(max(a, b))
        g = g.drop([t for t in drop if t in g.index])
        gw, sw = GROWTH.get(sec, GROWTH["default"]), STABILITY.get(sec, STABILITY["default"])
        S = pd.DataFrame(index=g.index)
        for k in set(gw) | set(sw):
            if k in PRICE_METRICS:
                S[k] = pscore[k].reindex(g.index)
                continue
            if k not in g:
                S[k] = np.nan
                continue
            col = pd.Series(np.nan, index=g.index)
            ind = members.industry.reindex(g.index)
            for _, idx in ind.groupby(ind).groups.items():
                if sec in ("REITs", "Communications"):
                    continue
                vals = g.loc[idx, k]
                if vals.notna().sum() >= 10:
                    col.loc[idx] = percentile_score(vals, k in LOWER_IS_BETTER)
            rest = col.isna() & g[k].notna()
            if rest.any():
                col.loc[rest] = percentile_score(g[k], k in LOWER_IS_BETTER).loc[rest]
            S[k] = col
        G = sum(S[k] * w for k, w in gw.items()) / sum(gw.values())
        St = sum(S[k] * w for k, w in sw.items()) / sum(sw.values())
        comp = gw_by_sector[sec] * G + (1 - gw_by_sector[sec]) * St
        rows.append(pd.DataFrame({"sector": sec, "growth": G, "stability": St, "composite": comp}).dropna())
    return pd.concat(rows)
