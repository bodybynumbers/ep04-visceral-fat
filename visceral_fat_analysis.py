"""Episode 4 (visceral fat): does waist-to-height (the "string test") track visceral fat better than BMI?

CDC NHANES public files: body scans (DXA) 2011-2018, waist and height 1999-2023.

Usage: python -I visceral_fat_analysis.py OUT_DIR RAW_DIR [RAW_DIR ...]
Writes OUT_DIR/results.json. The 1,000-rep bootstrap takes about a minute.

Parts
  A  Published benchmarks: Xu 2022, two NCHS reports, Bennett 2023
  B  Correlation with visceral fat, waist-to-height (WHtR) minus BMI
  C  Catch rate in the top quarter of visceral fat, at matched false-alarm rates
  D  What the string test tells one person (pass/fail at half your height)
  E  Same BMI, different insides
  F  Pass rate by age, 1999-2000 / 1999-2002 vs 2021-2023
  G  EXPLORATORY, added after the first run: everyday cut-offs head to head (WHtR 0.5 vs BMI 25, WHtR 0.6 vs
     BMI 30), and the change in pass rates. Part D showed that failing at half your height says little on its
     own, because about 78% of adults 20-59 fail. England's NICE guidance has a second band starting at 0.6, so
     that is compared with BMI 30. 0.608 = half your height plus one hand, if a hand is 10.8% of height.

Definitions fixed on 15 Dec 2026, before the first run of parts B-F
  Population B-E : adults 20-59, not pregnant, examined, BMI and waist measured, valid DXA visceral
                   fat (DXXVATV == 0), NHANES 2011-2018. Men and women analysed separately.
  Missing scans  : weight x 1 / P(valid scan | cycle, sex, age 20-39/40-59, BMI band).
                   This reweighted result is the PRIMARY one; the raw one is reported beside it.
  Correlation gap: Pearson, survey-weighted; 95% CI by Taylor linearisation (influence function),
                   cross-checked with a Rao-Wu PSU bootstrap that redoes the reweighting each time.
  Top quarter    : visceral fat area at or above the sex-specific weighted 75th percentile.
                   A yardstick, not a medical cut-off.
  Same false-alarm rate: PRIMARY reference = the rate BMI >= 30 gives in that sex. Also reported:
                   BMI >= 25, WHtR >= 0.5, and fixed 10% and 20%. Every one is reported.
  Pass           : waist under half of height (WHtR < 0.5).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nhanes_lib import STD_ADULT, age_group, estimate, read  # noqa: E402

if len(sys.argv) < 3:
    sys.exit(f"usage: python -I {Path(sys.argv[0]).name} OUT_DIR RAW_DIR [RAW_DIR ...]")
OUT = Path(sys.argv[1])
DIRS = sys.argv[2:]
OUT.mkdir(parents=True, exist_ok=True)
CYC = [("", "1999-2000"), ("_B", "2001-2002"), ("_C", "2003-2004"), ("_D", "2005-2006"), ("_E", "2007-2008"),
       ("_F", "2009-2010"), ("_G", "2011-2012"), ("_H", "2013-2014"), ("_I", "2015-2016"), ("_J", "2017-2018"),
       ("_L", "2021-2023")]
DXA = ["2011-2012", "2013-2014", "2015-2016", "2017-2018"]
STD2 = {k: STD_ADULT[k] for k in ("20-39", "40-59")}
BANDS = ["<25", "25-29.9", "30-34.9", "35-39.9", "40+"]
N_BOOT, SEED = 1000, 20270112
R = {}


# ---------------------------------------------------------------- load
def load():
    fr = []
    for i, (s, lab) in enumerate(CYC):
        d = read(f"DEMO{s}", DIRS)
        keep = [c for c in ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDEXPRG", "RIDRETH1", "RIDSTATR", "SDMVSTRA", "SDMVPSU",
                            "WTMEC2YR", "WTMEC4YR"] if c in d]
        d = d[keep].merge(read(f"BMX{s}", DIRS)[["SEQN", "BMXWAIST", "BMXHT", "BMXWT", "BMXBMI"]], on="SEQN", how="left")
        if lab in DXA:
            a = read(f"DXXAG{s}", DIRS)[["SEQN", "DXXAGST", "DXXVATV", "DXXVFATA", "DXXSATA"]]
            d = d.merge(a, on="SEQN", how="left")
        d["cycle"], d["k"] = lab, i
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["strata"], d["psu"] = d.SDMVSTRA, d.SDMVPSU
    d["w"] = d.WTMEC2YR.fillna(0.0)
    d["male"] = d.RIAGENDR == 1
    d["preg"] = d.RIDEXPRG == 1
    d["ag"] = age_group(d.RIDAGEYR)
    d["whtr"] = d.BMXWAIST / d.BMXHT
    d["vat"], d["sat"] = d.DXXVFATA, d.DXXSATA
    d["vat_ok"] = (d.DXXVATV == 0) & d.vat.notna() & d.sat.notna()
    d["band"] = pd.cut(d.BMXBMI, [0, 25, 30, 35, 40, 999], right=False, labels=BANDS).astype(object)
    d["a2059"] = d.RIDAGEYR.between(20, 59) & ~d.preg
    return d


D = load()
X = D[D.cycle.isin(DXA)].reset_index(drop=True).copy()   # 2011-2018, the scan years
X["w4"] = X.w / 4
SEX = {"men": lambda d: d.male, "women": lambda d: ~d.male, "all": lambda d: pd.Series(True, index=d.index)}


def add_ipw(d, w):
    """w / P(valid scan | cell) for people with a valid scan, 0 for everyone else."""
    elig = d.a2059 & (d.RIDSTATR == 2) & d.BMXBMI.notna()
    cell = d.cycle.astype(str) + d.male.astype(str) + d.ag.astype(str) + d.band.astype(str)
    num = (w * d.vat_ok).where(elig, 0.0).groupby(cell).sum()
    den = w.where(elig, 0.0).groupby(cell).sum()
    p = cell.map(num / den.replace(0, np.nan))
    return (w / p.replace(0, np.nan)).where(elig & d.vat_ok, 0.0).fillna(0.0)


X["ipw"] = add_ipw(X, X.w4)
SCAN = X.a2059 & X.vat_ok & X.BMXWAIST.notna() & X.BMXHT.notna() & X.BMXBMI.notna()


def ci(est, se, df, k=1.0, nd=2):
    q = stats.t.ppf(0.975, df)
    return {"est": round(est * k, nd), "lo": round((est - q * se) * k, nd), "hi": round((est + q * se) * k, nd)}


def est_ci(d, y, w, dom, k=1.0, nd=2, by=None, std=None):
    r = estimate(d, y, w, dom, by, std)
    if r is None:
        return None
    return {**ci(r[0], r[1], r[2], k, nd), "n": r[3]}


# ---------------------------------------------------------------- A. published benchmarks
# Xu 2022 (doi:10.3390/ijerph191912103), Table 2, ages 18-59: visceral fat area in cm2 and the
# visceral-to-subcutaneous ratio, as (mean, CI low, CI high)
XU_2022 = {
    ("all", "2011-2012"): ((102.4, 96.4, 108.41), (0.35, 0.33, 0.36)),
    ("men", "2011-2012"): ((108.3, 102.02, 114.57), (0.45, 0.44, 0.46)),
    ("women", "2011-2012"): ((95.85, 89.13, 102.57), (0.23, 0.22, 0.25)),
    ("all", "2013-2014"): ((103.7, 100.77, 106.63), (0.34, 0.33, 0.35)),
    ("men", "2013-2014"): ((110.09, 105.87, 114.31), (0.44, 0.43, 0.45)),
    ("women", "2013-2014"): ((96.98, 93.29, 100.68), (0.23, 0.23, 0.24)),
    ("all", "2015-2016"): ((107.47, 103.05, 111.89), (0.35, 0.35, 0.36)),
    ("men", "2015-2016"): ((114.31, 109.14, 119.48), (0.46, 0.45, 0.47)),
    ("women", "2015-2016"): ((100.35, 95.25, 105.46), (0.24, 0.23, 0.25)),
    ("all", "2017-2018"): ((99.64, 94.26, 105.03), (0.34, 0.32, 0.35)),
    ("men", "2017-2018"): ((107.37, 101.93, 112.81), (0.44, 0.42, 0.45)),
    ("women", "2017-2018"): ((91.1, 83.72, 98.49), (0.22, 0.22, 0.23)),
}
# NCHS mean waist in cm, adults 20+: Vital Health Stat 3(39), 2016 and 3(46), 2021
NCHS_WAIST = {("men", "2011-2014"): 101.5, ("women", "2011-2014"): 96.9, ("men", "2015-2018"): 102.9, ("women", "2015-2018"): 98.4}


def part_a():
    xu, waist = [], []
    for (sex, per), (area, ratio) in XU_2022.items():
        dom = X.RIDAGEYR.between(18, 59) & X.vat_ok & SEX[sex](X) & (X.cycle == per)
        for lab, y, (m, lo, hi) in (("visceral fat, cm2", X.vat, area), ("visceral / under-skin", X.vat / X.sat, ratio)):
            e = estimate(X, y, X.w4, dom)
            xu.append(dict(measure=lab, group=sex, period=per, published=m, ours=round(e[0], 3), n=e[3], inside_published_ci=bool(lo <= e[0] <= hi)))
    for (sex, per), m in NCHS_WAIST.items():
        cy = [c for c in DXA if int(per[:4]) <= int(c[:4]) <= int(per[5:])]
        e = estimate(X, X.BMXWAIST, X.w4, X.cycle.isin(cy) & (X.RIDAGEYR >= 20) & ~X.preg & SEX[sex](X) & X.BMXWAIST.notna())
        waist.append(dict(group=sex, period=per, published=m, ours=round(e[0], 2), n=e[3], matches=bool(abs(e[0] - m) <= 0.06)))
    val = {c: int((X.cycle.eq(c) & X.vat_ok).sum()) for c in DXA}
    R["A_benchmarks"] = {
        "Xu_2022": xu, "NCHS_waist": waist,
        # Bennett 2023, doi:10.1002/oby.23888. One adult (2011-12) has a value but no validity code, so we leave them out
        "Bennett_2023": {"scans_published": 19270, "scans_ours": int(X.vat.notna().sum()), "ages_20_59_published": 11972,
                         "ages_20_59_ours": int((X.vat.notna() & X.RIDAGEYR.between(20, 59)).sum())},
        "valid_by_cycle": val, "valid_total": sum(val.values())}
    bn = R["A_benchmarks"]["Bennett_2023"]
    bad = [r for r in xu if not r["inside_published_ci"]] + [r for r in waist if not r["matches"]]
    print(f"benchmarks: Xu 2022 {len(xu)} means, NCHS {len(waist)} means, {len(bad)} mismatches;",
          f"scans {bn['scans_ours']:,} of {bn['scans_published']:,}, ages 20-59 {bn['ages_20_59_ours']:,} of {bn['ages_20_59_published']:,}")


def part_trend():
    """2011-18 slopes per 2-year cycle, ages 20-59, adjusted for age (and sex); missing values left out."""
    scan = X.a2059 & (X.RIDSTATR == 2) & X.BMXBMI.notna() & X.vat_ok
    o = {}
    for s in ("all", "men", "women"):
        sm = SEX[s](X)
        o[s] = {}
        for lab, y, dom, w in (("waist_cm, everyone measured", X.BMXWAIST, X.a2059, X.w4),
                               ("waist_cm, scanned, reweighted", X.BMXWAIST, scan, X.ipw),
                               ("visceral_cm2, reweighted", X.vat, scan, X.ipw),
                               ("under_skin_cm2, reweighted", X.sat, scan, X.ipw)):
            b, se = slope(y, dom & sm & y.notna(), w, s == "all")
            o[s][lab] = {**ci(b, se, DF), "n": int((dom & sm & y.notna()).sum())}
    R["A2_trends_2011_2018"] = o


def slope(y, dom, w, with_sex):
    d, ww, yy = X, (w * dom).to_numpy(float), y.fillna(0).to_numpy(float)
    cols = [np.ones(len(d)), d.k.to_numpy(float)] + ([d.male.to_numpy(float)] if with_sex else []) + [d.RIDAGEYR.to_numpy(float)]
    M = np.column_stack(cols)
    A = np.linalg.inv((M.T * ww) @ M)
    b = A @ ((M.T * ww) @ yy)
    U = (M * (ww * (yy - M @ b))[:, None]) @ A.T
    return b[1], lin_se(U[:, 1])


# ---------------------------------------------------------------- survey helpers
PSU_KEY = X.strata.astype(int).astype(str) + "_" + X.psu.astype(int).astype(str)
PSU_ID, PSU_UNI = pd.factorize(PSU_KEY)
PSU_STR = np.array([int(u.split("_")[0]) for u in PSU_UNI])
DF = len(PSU_UNI) - len(np.unique(PSU_STR))


def lin_se(z):
    tot = np.bincount(PSU_ID, weights=z, minlength=len(PSU_UNI))
    v = 0.0
    for h in np.unique(PSU_STR):
        t = tot[PSU_STR == h]
        if len(t) > 1:
            v += len(t) / (len(t) - 1) * ((t - t.mean()) ** 2).sum()
    return float(np.sqrt(v))


def wq(x, w, q):
    x, w = np.asarray(x, float), np.asarray(w, float)
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def corr_if(a, b, w, dom):
    """Weighted Pearson r and each person's influence value (already multiplied by w / W)."""
    ww = np.where(dom, w, 0.0).astype(float)
    W = ww.sum()
    a, b = np.nan_to_num(np.asarray(a, float)), np.nan_to_num(np.asarray(b, float))
    u, v = a - (ww * a).sum() / W, b - (ww * b).sum() / W
    u, v = u / np.sqrt((ww * u * u).sum() / W), v / np.sqrt((ww * v * v).sum() / W)
    r = (ww * u * v).sum() / W
    return float(r), ww / W * (u * v - r / 2 * (u * u + v * v))


def resid_on(y, zs, w, dom):
    """Residual of y on an intercept and the columns zs, survey-weighted, inside dom."""
    ww = np.where(dom, w, 0.0).astype(float)
    M = np.column_stack([np.ones(len(X))] + [np.nan_to_num(np.asarray(z, float)) for z in zs])
    yy = np.nan_to_num(np.asarray(y, float))
    b = np.linalg.solve((M.T * ww) @ M, (M.T * ww) @ yy)
    return yy - M @ b


def boot_factors():
    """Rao-Wu rescaling bootstrap: resample n_h - 1 PSUs per stratum."""
    rng = np.random.default_rng(SEED)
    F = np.zeros((N_BOOT, len(PSU_UNI)))
    for h in np.unique(PSU_STR):
        ix = np.where(PSU_STR == h)[0]
        n = len(ix)
        if n == 1:
            F[:, ix] = 1.0
            continue
        pick = rng.integers(0, n, size=(N_BOOT, n - 1))
        for j in range(n):
            F[:, ix[j]] = (pick == j).sum(axis=1) * n / (n - 1)
    return F


def roc(score, top, w):
    """Weighted ROC as two arrays (false-alarm rate, catch rate), highest score flagged first."""
    o = np.argsort(-score, kind="stable")
    s, t, ww = score[o], top[o], w[o]
    tp, fp = np.cumsum(ww * t), np.cumsum(ww * ~t)
    last = np.r_[s[1:] != s[:-1], True]
    return np.r_[0, fp[last] / fp[-1]], np.r_[0, tp[last] / tp[-1]]


REFS = ["BMI>=30", "BMI>=25", "WHtR>=0.5", "10%", "20%"]


def catch(sub, w):
    """Catch rates of WHtR and BMI for the top quarter of visceral fat, at matched false-alarm rates."""
    vat, wh, bm = sub["vat"], sub["whtr"], sub["bmi"]
    keep = w > 0
    vat, wh, bm, w = vat[keep], wh[keep], bm[keep], w[keep]
    top = vat >= wq(vat, w, .75)
    f1, t1 = roc(wh, top, w)
    f2, t2 = roc(bm, top, w)
    neg = w[~top].sum()
    fa = {"BMI>=30": w[~top & (bm >= 30)].sum() / neg, "BMI>=25": w[~top & (bm >= 25)].sum() / neg,
          "WHtR>=0.5": w[~top & (wh >= .5)].sum() / neg, "10%": .10, "20%": .20}
    out = []
    for k in REFS:
        a, b = np.interp(fa[k], f1, t1), np.interp(fa[k], f2, t2)
        out += [fa[k], a, b, a - b]
    auc1, auc2 = np.trapezoid(t1, f1), np.trapezoid(t2, f2)
    return np.array(out + [auc1, auc2, auc1 - auc2]) * 100


def prep(dom):
    s = X[dom]
    return {"vat": s.vat.to_numpy(float), "whtr": s.whtr.to_numpy(float), "bmi": s.BMXBMI.to_numpy(float)}


# ---------------------------------------------------------------- B and C
def part_bc():
    F = boot_factors()
    boot_w = []
    base = X.w4.to_numpy()
    for b in range(N_BOOT):
        boot_w.append(add_ipw(X, pd.Series(base * F[b][PSU_ID], index=X.index)).to_numpy())
    BW = np.array(boot_w)
    R["design"] = {"psus": len(PSU_UNI), "strata": int(len(np.unique(PSU_STR))), "df": DF, "bootstrap_reps": N_BOOT,
                   "n_with_everything": int(SCAN.sum())}

    out = {}
    for sex in ("men", "women"):
        dom = (SCAN & SEX[sex](X)).to_numpy()
        res = {"n": int(dom.sum())}
        for nm, w in (("reweighted", X.ipw.to_numpy()), ("raw", base)):
            r1, z1 = corr_if(X.whtr, X.vat, w, dom)
            r2, z2 = corr_if(X.BMXBMI, X.vat, w, dom)
            r3, z3 = corr_if(X.BMXWAIST, X.vat, w, dom)
            res[nm] = {"r_WHtR": ci(r1, lin_se(z1), DF, nd=3), "r_BMI": ci(r2, lin_se(z2), DF, nd=3),
                       "r_waist": ci(r3, lin_se(z3), DF, nd=3), "gap_WHtR_minus_BMI": ci(r1 - r2, lin_se(z1 - z2), DF, nd=3),
                       "variance_explained_pct": {"WHtR": round(r1 ** 2 * 100, 1), "BMI": round(r2 ** 2 * 100, 1)}}
        gaps = [corr_if(X.whtr, X.vat, w, dom)[0] - corr_if(X.BMXBMI, X.vat, w, dom)[0] for w in BW]
        res["gap_bootstrap_95"] = [round(float(q), 3) for q in np.percentile(gaps, [2.5, 97.5])]

        # sensitivity: does the edge survive once age is known? rank correlation? each cycle? each group?
        sens = {}
        w = X.ipw.to_numpy()
        ya = resid_on(X.vat, [X.RIDAGEYR], w, dom)
        p1, q1 = corr_if(resid_on(X.whtr, [X.RIDAGEYR], w, dom), ya, w, dom)
        p2, q2 = corr_if(resid_on(X.BMXBMI, [X.RIDAGEYR], w, dom), ya, w, dom)
        sens["holding_age_fixed"] = {"WHtR": round(p1, 3), "BMI": round(p2, 3), "gap": ci(p1 - p2, lin_se(q1 - q2), DF, nd=3)}

        def gap(sub_dom):
            a, za = corr_if(X.whtr, X.vat, w, sub_dom)
            b, zb = corr_if(X.BMXBMI, X.vat, w, sub_dom)
            return {"WHtR": round(a, 3), "BMI": round(b, 3), "gap": ci(a - b, lin_se(za - zb), DF, nd=3), "n": int(sub_dom.sum())}

        for lab, m in {"age 20-39": X.RIDAGEYR < 40, "age 40-59": X.RIDAGEYR >= 40, **{c: X.cycle == c for c in DXA},
                       "Mexican American": X.RIDRETH1 == 1, "Other Hispanic": X.RIDRETH1 == 2, "White": X.RIDRETH1 == 3,
                       "Black": X.RIDRETH1 == 4, "Other incl. Asian": X.RIDRETH1 == 5,
                       "BMI under 25": X.BMXBMI < 25, "BMI 25-29.9": X.BMXBMI.between(25, 29.999),
                       "BMI 30+": X.BMXBMI >= 30}.items():
            sens[lab] = gap(dom & m.to_numpy())
        rk = X.loc[dom, ["whtr", "BMXBMI", "vat"]].rank()
        full = rk.reindex(X.index)
        s1, s2 = corr_if(full.whtr, full.vat, w, dom)[0], corr_if(full.BMXBMI, full.vat, w, dom)[0]
        sens["rank_correlation"] = {"WHtR": round(s1, 3), "BMI": round(s2, 3), "gap": round(s1 - s2, 3)}
        res["sensitivity"] = sens
        out[sex] = res
    out["string_beats_BMI_in_both_sexes"] = all(out[s]["reweighted"]["gap_WHtR_minus_BMI"]["lo"] > 0 for s in ("men", "women"))
    R["B_title_rule"] = out

    # C
    cr = {}
    P = {s: (SCAN & SEX[s](X)).to_numpy() for s in ("men", "women")}
    S = {s: prep(P[s]) for s in P}
    share = {s: X.ipw.to_numpy()[P[s]].sum() for s in P}

    def both(wvec):
        m, f = catch(S["men"], wvec[P["men"]]), catch(S["women"], wvec[P["women"]])
        a, b = wvec[P["men"]].sum(), wvec[P["women"]].sum()
        return m, f, (a * m + b * f) / (a + b)      # each sex has its own top quarter, so weight by sex share

    pt = both(X.ipw.to_numpy())
    raw = both(base)
    BT = [both(w) for w in BW]
    for i, s in enumerate(("men", "women", "everyone")):
        bt = np.array([b[i] for b in BT])
        lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
        tab = {}
        for j, k in enumerate(REFS):
            q = 4 * j
            tab[k] = {"false_alarm_pct": round(pt[i][q], 1), "WHtR_catches_per_100": round(pt[i][q + 1], 1),
                      "BMI_catches_per_100": round(pt[i][q + 2], 1),
                      "extra_per_100": {"est": round(pt[i][q + 3], 1), "lo": round(lo[q + 3], 1), "hi": round(hi[q + 3], 1)},
                      "extra_per_100_raw_weights": round(raw[i][q + 3], 1)}
        tab["AUC"] = {"WHtR": round(pt[i][-3], 1), "BMI": round(pt[i][-2], 1),
                      "gap": {"est": round(pt[i][-1], 1), "lo": round(lo[-1], 1), "hi": round(hi[-1], 1)}}
        cr[s] = tab
    cr["share_men_pct"] = round(100 * share["men"] / sum(share.values()), 1)
    cr["at_least_3_more_per_100"] = cr["everyone"]["BMI>=30"]["extra_per_100"]["est"] >= 3
    cr["at_least_3_more_per_100_each_sex"] = {s: cr[s]["BMI>=30"]["extra_per_100"]["est"] >= 3 for s in ("men", "women")}
    R["C_catch_rate"] = cr


# ---------------------------------------------------------------- D and E
def part_de():
    d_, e_ = {}, {}
    top = pd.Series(False, index=X.index)
    above = pd.Series(False, index=X.index)
    cuts = {}
    for s in ("men", "women"):
        dom = SCAN & SEX[s](X)
        cuts[s] = {"p50": wq(X.vat[dom], X.ipw[dom], .5), "p75": wq(X.vat[dom], X.ipw[dom], .75)}
        top |= dom & (X.vat >= cuts[s]["p75"])
        above |= dom & (X.vat > cuts[s]["p50"])
    d_["visceral_fat_cutoffs_cm2"] = {s: {k: round(v, 1) for k, v in c.items()} for s, c in cuts.items()}
    T, A = top.astype(float), above.astype(float)
    for s in ("men", "women", "all"):
        m = SCAN & SEX[s](X)
        P_ = X.whtr < .5
        o = {}
        o["pass_pct"] = est_ci(X, P_.astype(float), X.ipw, m, 100, 1)
        for lab, g in {"passes string": P_, "fails string": ~P_, "fails, 0.5-0.59": X.whtr.between(.5, .59999),
                       "fails, 0.6+": X.whtr >= .6, "BMI under 25": X.BMXBMI < 25, "BMI 25+": X.BMXBMI >= 25,
                       "BMI under 30": X.BMXBMI < 30, "BMI 30+": X.BMXBMI >= 30,
                       "normal BMI, passes": X.BMXBMI.between(18.5, 24.999) & P_,
                       "normal BMI, fails": X.BMXBMI.between(18.5, 24.999) & ~P_,
                       "overweight BMI, passes": X.BMXBMI.between(25, 29.999) & P_,
                       "overweight BMI, fails": X.BMXBMI.between(25, 29.999) & ~P_}.items():
            o[lab] = {"share_of_adults_pct": est_ci(X, g.astype(float), X.ipw, m, 100, 1),
                      "in_top_quarter_pct": est_ci(X, T, X.ipw, m & g, 100, 1),
                      "above_median_pct": est_ci(X, A, X.ipw, m & g, 100, 1),
                      "mean_visceral_cm2": est_ci(X, X.vat, X.ipw, m & g, 1, 1)}
        o["top_quarter_caught_pct"] = {k: est_ci(X, v.astype(float), X.ipw, m & top, 100, 1) for k, v in
                                       {"fails string": ~P_, "BMI 25+": X.BMXBMI >= 25, "BMI 30+": X.BMXBMI >= 30}.items()}
        o["false_alarm_pct"] = {k: est_ci(X, v.astype(float), X.ipw, m & ~top, 100, 1) for k, v in
                                {"fails string": ~P_, "BMI 25+": X.BMXBMI >= 25, "BMI 30+": X.BMXBMI >= 30}.items()}
        d_[s] = o
    R["D_string_test"] = d_

    for s in ("men", "women"):
        m = SCAN & SEX[s](X)
        o = {}
        for lo, hi in ((22, 23), (24, 25), (27, 28), (29, 30), (27, 29), (32, 33)):
            g = m & (X.BMXBMI >= lo) & (X.BMXBMI < hi)
            v, w = X.vat[g], X.ipw[g]
            q = {p: wq(v, w, p / 100) for p in (10, 25, 50, 75, 90)}
            o[f"BMI {lo}-{hi}"] = {"n": int(g.sum()), **{f"p{k}": round(x, 0) for k, x in q.items()},
                                   "p90_over_p10": round(q[90] / q[10], 1),
                                   "waist_cm_of_low_vs_high_quarter": [round(wq(X.BMXWAIST[g & (X.vat <= q[25])], X.ipw[g & (X.vat <= q[25])], .5), 1),
                                                                      round(wq(X.BMXWAIST[g & (X.vat >= q[75])], X.ipw[g & (X.vat >= q[75])], .5), 1)]}
        # extra variance explained beyond BMI (and beyond BMI + age)
        w = X.ipw.to_numpy()
        dm = m.to_numpy()

        def r2(zs):
            res = resid_on(X.vat, zs, w, dm)
            ww = np.where(dm, w, 0)
            y = X.vat.fillna(0).to_numpy()
            mu = (ww * y).sum() / ww.sum()
            return round(100 * (1 - (ww * res ** 2).sum() / (ww * (y - mu) ** 2).sum()), 1)

        o["visceral_variation_explained_pct"] = {"BMI": r2([X.BMXBMI]), "WHtR": r2([X.whtr]), "BMI+WHtR": r2([X.BMXBMI, X.whtr]),
                                                 "age": r2([X.RIDAGEYR]), "BMI+age": r2([X.BMXBMI, X.RIDAGEYR]),
                                                 "WHtR+age": r2([X.whtr, X.RIDAGEYR]),
                                                 "BMI+WHtR+age": r2([X.BMXBMI, X.whtr, X.RIDAGEYR])}
        e_[s] = o
    R["E_same_BMI"] = e_


# ---------------------------------------------------------------- F
def part_f():
    D["dec"] = pd.cut(D.RIDAGEYR, [20, 30, 40, 50, 60, 70, 80, 200], right=False,
                      labels=["20s", "30s", "40s", "50s", "60s", "70s", "80+"]).astype(object)
    D["ok"] = (D.whtr < .5).astype(float)
    w4yr = D.WTMEC4YR if "WTMEC4YR" in D else None
    out = {}
    for per, cyc in {"1999-2000": ["1999-2000"], "1999-2002": ["1999-2000", "2001-2002"], "2017-2018": ["2017-2018"],
                     "2021-2023": ["2021-2023"]}.items():
        sub = D[D.cycle.isin(cyc)]
        w = sub.w if per != "1999-2002" else w4yr[sub.index]      # CDC: pool 1999-2002 with the 4-year weight
        base = (sub.RIDAGEYR >= 20) & ~sub.preg & sub.whtr.notna()
        o = {}
        for s in ("all", "men", "women"):
            m = base & SEX[s](sub)
            o[s] = {"all ages, age-standardised": est_ci(sub, sub.ok, w, m, 100, 1, "ag", STD_ADULT),
                    "all ages, crude": est_ci(sub, sub.ok, w, m, 100, 1)}
            for dec in ["20s", "30s", "40s", "50s", "60s", "70s", "80+"]:
                r = est_ci(sub, sub.ok, w, m & (sub.dec == dec), 100, 1)
                r["half_width"] = round((r["hi"] - r["lo"]) / 2, 1)
                r["enough_people"] = bool(r["n"] >= 300 and r["half_width"] <= 5)
                o[s][dec] = r
            for lab, m2 in {"20-39": sub.RIDAGEYR < 40, "40-59": sub.RIDAGEYR.between(40, 59), "60+": sub.RIDAGEYR >= 60}.items():
                r = est_ci(sub, sub.ok, w, m & m2, 100, 1)
                r["half_width"] = round((r["hi"] - r["lo"]) / 2, 1)
                r["enough_people"] = bool(r["n"] >= 300 and r["half_width"] <= 5)
                o[s][lab] = r
        out[per] = o
    R["F_pass_rate"] = out


# ---------------------------------------------------------------- G (exploratory, added after the first run)
def part_g():
    top = pd.Series(False, index=X.index)
    for s in ("men", "women"):
        m = SCAN & SEX[s](X)
        top |= m & (X.vat >= wq(X.vat[m], X.ipw[m], .75))
    o = {}
    for s in ("all", "men", "women"):
        m = SCAN & SEX[s](X)
        o[s] = {}
        for lab, a, b in (("WHtR 0.5 vs BMI 25", X.whtr >= .5, X.BMXBMI >= 25), ("WHtR 0.6 vs BMI 30", X.whtr >= .6, X.BMXBMI >= 30),
                          ("WHtR 0.608 vs BMI 30", X.whtr >= .608, X.BMXBMI >= 30)):
            a, b = a.astype(float), b.astype(float)
            o[s][lab] = {
                "flagged_pct": [est_ci(X, v, X.ipw, m, 100, 1) for v in (a, b)],
                "caught_per_100_high": [est_ci(X, v, X.ipw, m & top, 100, 1) for v in (a, b)],
                "caught_difference": est_ci(X, a - b, X.ipw, m & top, 100, 1),
                "false_alarms_per_100_others": [est_ci(X, v, X.ipw, m & ~top, 100, 1) for v in (a, b)],
                "false_alarm_difference": est_ci(X, a - b, X.ipw, m & ~top, 100, 1),
                "chance_high_if_flagged_pct": [est_ci(X, top.astype(float), X.ipw, m & (v == 1), 100, 1) for v in (a, b)]}
        ps = m & (X.whtr < .5)
        o[s]["people who pass: count, count in top quarter (unweighted)"] = [int(ps.sum()), int((ps & top).sum())]
        nb = m & (X.BMXBMI < 25)
        o[s]["BMI under 25: count, count in top quarter (unweighted)"] = [int(nb.sum()), int((nb & top).sum())]
        o[s]["chance of being in the top quarter, % by band"] = {
            k: est_ci(X, top.astype(float), X.ipw, m & (X.whtr >= a) & (X.whtr < b), 100, 1)
            for k, a, b in (("under 0.5", 0, .5), ("0.50-0.54", .5, .55), ("0.55-0.59", .55, .6), ("0.60-0.64", .6, .65), ("0.65+", .65, 9))}
    R["G_everyday_cutoffs_EXPLORATORY"] = o

    ch = {}
    a = D[D.cycle.isin(["1999-2000", "2001-2002"])]
    b = D[D.cycle == "2021-2023"]
    for s in ("all", "men", "women"):
        ch[s] = {}
        for lab, lo, hi in (("age-standardised 20+", 20, 200), ("20-39", 20, 39), ("40-59", 40, 59), ("60+", 60, 200)):
            e = []
            for d, w in ((a, a.WTMEC4YR), (b, b.w)):
                m = d.RIDAGEYR.between(lo, hi) & ~d.preg & d.whtr.notna() & SEX[s](d)
                e.append(estimate(d, (d.whtr < .5).astype(float), w, m, *(("ag", STD_ADULT) if hi == 200 and lo == 20 else (None, None))))
            dd, se = e[1][0] - e[0][0], np.hypot(e[0][1], e[1][1])
            ch[s][lab] = {"1999-2002": round(e[0][0] * 100, 1), "2021-2023": round(e[1][0] * 100, 1),
                          "change": ci(dd, se, min(e[0][2], e[1][2]), 100, 1)}
    R["G_pass_rate_change"] = ch


if __name__ == "__main__":
    part_a()
    part_trend()
    part_bc()
    part_de()
    part_f()
    part_g()
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=lambda v: v.item()))
    print("wrote", OUT / "results.json")
