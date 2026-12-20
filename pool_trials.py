"""Episode 4: our own pooling of the trials on exercise, eating less and visceral fat.

Input: data/trial_effects_recchia2023.csv, the effects plotted in Figures 1 and 3 of Recchia 2023
(Br J Sports Med 57:1035, doi:10.1136/bjsports-2022-106304). One row per plotted effect, each checked by eye
against the paper's figures.

A. Replication  - pool the rows exactly as plotted, and compare with the paper's own result.
B. One row per trial - average arms and subgroups within a trial first, so a trial with four rows doesn't
   count four times. This is the version in the film. Arms that share a control group are correlated (RHO).
C. Head to head (EXPLORATORY, added after seeing the rows) - the trials that tested both methods against
   the same control group.

Effects are standardised mean differences; negative = visceral fat fell more than in the control group.

Usage: python -I pool_trials.py data/trial_effects_recchia2023.csv OUT_DIR
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, stats

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RHO = 0.5                       # correlation between two arms that share one control group
PAPER = {"exercise": (-0.28, -0.37, -0.19), "calorie_restriction": (-0.53, -0.71, -0.35)}
# Two effects per arm = two separate groups of people, not two outcomes (the CSV labels them "outcome A/B").
# Wu 2017 (doi:10.1155/2017/5465869): Korean women (CT) and Mexican-American women (DXA, which Recchia's own rules exclude).
# Blond 2019: standard errors fit men (12/7 v 6) and women (11/10 v 6) analysed separately. Our inference, not stated in the paper.
INDEPENDENT_HALVES = {"Blond": {"a": ["Blond 2019 (1)", "Blond 2019 (3)"], "b": ["Blond 2019 (2)", "Blond 2019 (4)"]},
                      "Wu": {"a": ["Wu 2017 (1)", "Wu 2017 (3)"], "b": ["Wu 2017 (2)", "Wu 2017 (4)"]}}


def tau2_dl(y, v):
    w = 1 / v
    q = (w * (y - (w * y).sum() / w.sum()) ** 2).sum()
    return max(0.0, (q - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())), q


def tau2_sj(y, v):
    t0 = ((y - y.mean()) ** 2).mean()
    r = 1 / (v / t0 + 1)
    return (r * (y - (r * y).sum() / r.sum()) ** 2).sum() / (len(y) - 1)


def tau2_reml(y, v):
    def nll(t):
        w = 1 / (v + t)
        m = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + t).sum() + np.log(w.sum()) + (w * (y - m) ** 2).sum())
    return float(optimize.minimize_scalar(nll, bounds=(0, 2), method="bounded", options={"xatol": 1e-8}).x)


def plain(x):
    return {k: plain(v) for k, v in x.items()} if isinstance(x, dict) else [plain(v) for v in x] if isinstance(x, list) else x.item() if hasattr(x, "item") else x


def pool(y, v, method="DL", hk=False):
    y, v = np.asarray(y, float), np.asarray(v, float)
    k = len(y)
    t2 = {"DL": lambda: tau2_dl(y, v)[0], "SJ": lambda: tau2_sj(y, v), "REML": lambda: tau2_reml(y, v), "FE": lambda: 0.0}[method]()
    w = 1 / (v + t2)
    m = (w * y).sum() / w.sum()
    if hk:
        s, c = np.sqrt((w * (y - m) ** 2).sum() / (k - 1) / w.sum()), stats.t.ppf(0.975, k - 1)
        p = 2 * stats.t.sf(abs(m / s), k - 1)
    else:
        s, c = np.sqrt(1 / w.sum()), stats.norm.ppf(0.975)
        p = 2 * stats.norm.sf(abs(m / s))
    q = tau2_dl(y, v)[1]
    return dict(k=k, est=round(m, 3), lo=round(m - c * s, 3), hi=round(m + c * s, 3), se=round(s, 4), p=float(f"{p:.2g}"),
                tau2=round(t2, 4), I2_pct=round(max(0.0, (q - (k - 1)) / q) * 100, 1) if q > 0 else 0.0)


def average(y, v, rho):
    """Mean of correlated effects, with the variance that correlation implies."""
    s = np.sqrt(np.asarray(v))
    c = np.outer(s, s) * rho
    np.fill_diagonal(c, v)
    return float(np.mean(y)), float(c.sum() / len(y) ** 2)


rows = []
for r in csv.DictReader(open(SRC)):
    e, lo, hi = (float(r[c]) for c in ("effect_size_d", "ci_low", "ci_high"))
    rows.append(dict(analysis=r["analysis"], label=r["label_in_figure"], trial=r["trial"], year=r["year"], arm=r["arm"], scan=r["scan"],
                     n1=float(r["n_intervention"] or "nan"), n0=float(r["n_control"]), y=e, lo=lo, hi=hi, v=((hi - lo) / 3.919928) ** 2))
for r in rows:                  # Schutte's two arms have 39 and 34 people; the figure doesn't say which row is which
    r["trial_id"] = f"{r['trial']} {r['year'].split('/')[-1]}"
R = {"source": "doi:10.1136/bjsports-2022-106304", "replication": {}, "per_trial": {}, "trials": {}}

# integrity: CI symmetric around the estimate, counts as the paper states
assert all(abs((r["lo"] + r["hi"]) / 2 - r["y"]) <= 0.011 for r in rows)
for a, k, n in (("exercise", 46, 26), ("calorie_restriction", 16, 15)):
    sub = [r for r in rows if r["analysis"] == a]
    assert len(sub) == k and len({r["trial_id"] for r in sub}) == n, (a, len(sub), len({r["trial_id"] for r in sub}))

# does the standard error fit the group sizes? sqrt(1/n1 + 1/n0) is the rough expectation
chk = [dict(label=r["label"], se=round(r["v"] ** 0.5, 3), expected=round((1 / r["n1"] + 1 / r["n0"]) ** 0.5, 3)) for r in rows if r["n1"] == r["n1"]]
R["se_vs_group_size"] = [c for c in chk if c["se"] / c["expected"] > 1.15 or c["se"] / c["expected"] < 0.85]

def one_row_per_trial(sub, a, rho=RHO):
    trials = []
    for t in dict.fromkeys(r["trial_id"] for r in sub):
        g = [r for r in sub if r["trial_id"] == t]
        halves = INDEPENDENT_HALVES.get(g[0]["trial"])
        if halves and a == "exercise":   # average arms within each half, then combine the halves as independent
            parts = [average([r["y"] for r in g if r["label"] in lab], [r["v"] for r in g if r["label"] in lab], rho)
                     for lab in halves.values() if any(r["label"] in lab for r in g)]
            w = np.array([1 / p[1] for p in parts])
            m, var = float((w * [p[0] for p in parts]).sum() / w.sum()), float(1 / w.sum())
        else:
            m, var = average([r["y"] for r in g], [r["v"] for r in g], rho)
        s = var ** 0.5
        trials.append(dict(trial=t, rows=len(g), scan=g[0]["scan"], est=round(m, 3), lo=round(m - 1.96 * s, 3), hi=round(m + 1.96 * s, 3), v=var))
    return sorted(trials, key=lambda d: d["est"])


for a in PAPER:
    sub = [r for r in rows if r["analysis"] == a]
    y, v = [r["y"] for r in sub], [r["v"] for r in sub]
    res = {"paper": PAPER[a], "DL": pool(y, v), "SJ_HK": pool(y, v, "SJ", True), "REML_HK": pool(y, v, "REML", True)}
    res["inside_paper_ci"] = all(PAPER[a][1] <= res[m]["est"] <= PAPER[a][2] for m in ("DL", "SJ_HK", "REML_HK"))
    R["replication"][a] = res
    trials = one_row_per_trial(sub, a)
    y, v = [t["est"] for t in trials], [t["v"] for t in trials]
    R["per_trial"][a] = {"DL": pool(y, v), "REML_HK": pool(y, v, "REML", True), "favour": sum(t["est"] < 0 for t in trials),
                         "ci_excludes_zero": sum(t["hi"] < 0 for t in trials),
                         "leave_one_out": [min(z := [pool(np.delete(y, i), np.delete(v, i))["est"] for i in range(len(y))]), max(z)]}
    R["trials"][a] = trials
    R["per_trial"][a]["rho_0_to_0.8"] = [pool([t["est"] for t in z], [t["v"] for t in z])["est"] for z in (one_row_per_trial(sub, a, 0.0), one_row_per_trial(sub, a, 0.8))]
    if a == "exercise":
        z = one_row_per_trial([r for r in sub if r["label"] not in ("Wu 2017 (2)", "Wu 2017 (4)")], a)
        R["per_trial"][a]["without_Wu_DXA_rows"] = pool([t["est"] for t in z], [t["v"] for t in z])
    # small-study check (Egger: standardised effect on precision)
    se = np.sqrt(v)
    eg = stats.linregress(1 / se, np.array(y) / se)
    R["per_trial"][a]["egger_intercept"] = round(eg.intercept, 2)
    R["per_trial"][a]["egger_p"] = round(2 * stats.t.sf(abs(eg.intercept / eg.intercept_stderr), len(y) - 2), 3)

e, c = R["per_trial"]["exercise"]["DL"], R["per_trial"]["calorie_restriction"]["DL"]
d, s = c["est"] - e["est"], (c["se"] ** 2 + e["se"] ** 2) ** 0.5
R["between_trials_diff"] = dict(what="eating less minus exercise, different trials", est=round(d, 3), lo=round(d - 1.96 * s, 3), hi=round(d + 1.96 * s, 3))

# C. same trial, same control group: exercise minus eating less
h2h = []
for t in ("Coker 2009", "Nordby 2012", "Ross 2000", "Ross 2004", "Koo 2010"):
    ex = next(r for r in rows if r["analysis"] == "exercise" and r["trial_id"] == t)
    cr = next(r for r in rows if r["analysis"] == "calorie_restriction" and r["trial_id"] == t)
    df = ex["y"] - cr["y"]
    var = 1 / ex["n1"] + 1 / cr["n1"] + df ** 2 / (2 * (ex["n1"] + cr["n1"]))
    h2h.append(dict(trial=t, exercise=ex["y"], eating_less=cr["y"], n_ex=int(ex["n1"]), n_cr=int(cr["n1"]), diff=round(df, 2),
                    lo=round(df - 1.96 * var ** 0.5, 2), hi=round(df + 1.96 * var ** 0.5, 2), v=var))
R["head_to_head"] = dict(trials=h2h, DL=pool([h["diff"] for h in h2h], [h["v"] for h in h2h]), people=sum(h["n_ex"] + h["n_cr"] for h in h2h),
                         REML_HK=pool([h["diff"] for h in h2h], [h["v"] for h in h2h], "REML", True))

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "forest.json").write_text(json.dumps(R := plain(R), indent=1))
for a in PAPER:
    print(f"\n{a}: paper {PAPER[a]}  inside the paper's CI: {R['replication'][a]['inside_paper_ci']}")
    for m in ("DL", "SJ_HK", "REML_HK"):
        print("  as plotted ", m, R["replication"][a][m])
    for k, x in R["per_trial"][a].items():
        print("  per trial  ", k, x)
print("\neating less - exercise, across trials:", R["between_trials_diff"])
print("SE doesn't fit group size:", *R["se_vs_group_size"], sep="\n  ")
print("\nhead to head (exercise - eating less):", R["head_to_head"]["DL"], R["head_to_head"]["REML_HK"], "people", R["head_to_head"]["people"])
for h in h2h:
    print("  ", {k: x for k, x in h.items() if k != "v"})
