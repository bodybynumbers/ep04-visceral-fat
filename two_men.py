"""Episode 4: the film's two men. Same BMI, very different visceral fat: how far apart does the string put them?

Exploratory, added after the main run. Men (and women) 20-59 with a BMI of 27-28, split by visceral fat into
the lowest tenth, the middle 80% and the highest tenth. "173-180 cm" repeats it for men of similar height.
Then the same BMI at different ages. These are small groups at the extremes: "typical", not national estimates.

Usage: python -I two_men.py OUT_DIR RAW_DIR [RAW_DIR ...]     Writes OUT_DIR/two_men.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visceral_fat_analysis as m  # noqa: E402

X, wq = m.X, m.wq


def share(g, cond):
    return round(100 * float(X.ipw[g & cond].sum() / X.ipw[g].sum()), 1)


def describe(g):
    w = X.ipw[g]
    return {"n": int(g.sum()), "visceral_median": round(wq(X.vat[g], w, .5)), "waist_cm_median": round(wq(X.BMXWAIST[g], w, .5), 1),
            "height_cm_median": round(wq(X.BMXHT[g], w, .5), 1), "age_median": round(wq(X.RIDAGEYR[g], w, .5)),
            "whtr_p10_p50_p90": [round(wq(X.whtr[g], w, q), 3) for q in (.1, .5, .9)],
            "under_half_pct": share(g, X.whtr < .5), "between_pct": share(g, X.whtr.between(.5, .59999)),
            "six_tenths_or_more_pct": share(g, X.whtr >= .6)}


out = {}
for lab, base in {
    "men BMI 27-28": X.male & X.BMXBMI.between(27, 27.999),
    "men BMI 27-28, 173-180 cm": X.male & X.BMXBMI.between(27, 27.999) & X.BMXHT.between(173, 180),
    "women BMI 27-28": ~X.male & X.BMXBMI.between(27, 27.999),
    "men BMI 29-30": X.male & X.BMXBMI.between(29, 29.999),
    "men BMI 25-30": X.male & X.BMXBMI.between(25, 29.999),
}.items():
    g = m.SCAN & base
    lo, hi = wq(X.vat[g], X.ipw[g], .1), wq(X.vat[g], X.ipw[g], .9)
    out[lab] = {"p10": round(lo), "p90": round(hi), "all": describe(g), "lowest tenth": describe(g & (X.vat <= lo)),
                "highest tenth": describe(g & (X.vat >= hi))}

# Same BMI at different ages: is the gap between the two men mostly an age gap?
for sex, sm in (("men", X.male), ("women", ~X.male)):
    for blab, a, b in (("BMI 27-28", 27, 27.999), ("BMI 25-30", 25, 29.999)):
        for al, lo, hi in (("20-29", 20, 29), ("30-39", 30, 39), ("40-49", 40, 49), ("50-59", 50, 59)):
            g = m.SCAN & sm & X.BMXBMI.between(a, b) & X.RIDAGEYR.between(lo, hi)
            out[f"AGE {sex} {blab} age {al}"] = {**{k: v for k, v in describe(g).items() if k != "age_median"},
                                                 "visceral_mean": m.est_ci(X, X.vat, X.ipw, g, 1, 0),
                                                 "waist_mean": m.est_ci(X, X.BMXWAIST, X.ipw, g, 1, 1),
                                                 "bmi_mean": m.est_ci(X, X.BMXBMI, X.ipw, g, 1, 1)}

(m.OUT / "two_men.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, json.dumps(v))
