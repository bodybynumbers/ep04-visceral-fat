"""Reusable NHANES helpers for Body by Numbers (extracted from Ep 1's reanalyze.py).

- read(): one XPT file, upper-case columns, SAS near-zero noise cleaned, one row per SEQN.
- estimate(): survey-weighted mean or proportion, directly standardised over any grouping
  column, with a Taylor-linearised SE over strata/PSUs (t with df = PSUs - strata).
- fmt(), diff(): 95% CI formatting and the change between two independent cycles.
- wquantile(): weighted quantile (point estimate only).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# NCHS 2000 US standard population, adults 20+ (as in NCHS Data Briefs)
STD_ADULT = {"20-39": 0.396579, "40-59": 0.371795, "60+": 0.231626}


def read(name, dirs):
    """Read NAME.xpt from the first directory in `dirs` that has it."""
    for d in dirs:
        p = Path(d) / f"{name}.xpt"
        if p.exists():
            df = pd.read_sas(p, format="xport")
            df.columns = [c.upper() for c in df.columns]
            num = df.select_dtypes(include=[np.number]).columns
            df[num] = df[num].mask(df[num].abs() < 1e-12, 0.0)
            return df.drop_duplicates("SEQN")
    raise FileNotFoundError(name)


def age_group(age):
    return pd.cut(age, [19.5, 39.5, 59.5, 200], labels=list(STD_ADULT)).astype(object)


def estimate(d, y, w, dom, by=None, std=None):
    """Weighted mean of y (a proportion if y is 0/1) in domain `dom`.
    If `by` (a column name of d) and `std` (dict value -> weight) are given, the estimate is
    directly standardised over the levels of `by`. Returns (est, se, df, n) or None if any
    standardisation cell has fewer than 10 people."""
    ok = (dom & y.notna() & w.notna() & (w > 0)).to_numpy()
    if by is None:
        cells = {None: 1.0}
        key = pd.Series(None, index=d.index)
    else:
        cells, key = std, d[by]
    tot = sum(cells.values())
    z = np.zeros(len(d))
    est = 0.0
    wv, yv, kv = w.to_numpy(), y.to_numpy(dtype=float), key.to_numpy()
    for lev, s in cells.items():
        g = ok & ((kv == lev) if by is not None else True)
        if g.sum() < 10:
            return None
        W = wv[g].sum()
        p = (wv[g] * yv[g]).sum() / W
        est += s / tot * p
        z[g] += s / tot * wv[g] * (yv[g] - p) / W
    t = pd.DataFrame({"h": d["strata"].to_numpy(), "j": d["psu"].to_numpy(), "z": z}).groupby(["h", "j"]).z.sum().reset_index()
    var = 0.0
    for _, grp in t.groupby("h"):
        k = len(grp)
        if k > 1:
            var += k / (k - 1) * ((grp.z - grp.z.mean()) ** 2).sum()
    df = t.j.size - t.h.nunique()
    return est, float(np.sqrt(var)), df, int(ok.sum())


def fmt(r, pct=True, nd=1):
    if r is None:
        return None
    est, se, df, n = r
    k = 100 if pct else 1
    q = stats.t.ppf(0.975, df)
    return {"est": round(est * k, nd), "lo": round((est - q * se) * k, nd), "hi": round((est + q * se) * k, nd),
            "se": round(se * k, nd + 1), "n": n}


def diff(a, b, pct=True):
    if a is None or b is None:
        return None
    d_ = b[0] - a[0]
    se = np.sqrt(a[1] ** 2 + b[1] ** 2)
    k = 100 if pct else 1
    p = 2 * (1 - stats.norm.cdf(abs(d_) / se))
    return {"change": round(d_ * k, 1), "lo": round((d_ - 1.96 * se) * k, 1), "hi": round((d_ + 1.96 * se) * k, 1),
            "p": float(f"{p:.2g}"), "ratio": round(b[0] / a[0], 2) if a[0] else None}


def wquantile(x, w, q):
    m = x.notna() & w.notna() & (w > 0)
    x, w = x[m].to_numpy(), w[m].to_numpy()
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, c, x))
