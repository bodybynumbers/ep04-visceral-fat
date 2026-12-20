"""Episode 4: everyone scanned, lined up by visceral fat within their own sex, and where the people who passed
the string test (waist under half of height) stand. 160 columns of people (unweighted heads); column = weighted
percentile of visceral fat for their sex, so the last 40 columns are the top quarter.

Usage: python -I lineup.py OUT_DIR RAW_DIR [RAW_DIR ...]     Writes OUT_DIR/lineup.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visceral_fat_analysis as E  # noqa: E402

X, N = E.X, 160
col, top = np.full(len(X), -1), np.zeros(len(X), bool)
for s in ("men", "women"):
    m = (E.SCAN & E.SEX[s](X)).to_numpy(); v, w = X.vat[m].to_numpy(), X.ipw[m].to_numpy()
    o = np.argsort(v, kind="stable"); c = (np.cumsum(w[o]) - w[o] / 2) / w.sum(); pct = np.empty(len(v)); pct[o] = c
    t = v >= E.wq(X.vat[m], X.ipw[m], .75); k = np.minimum((pct * N).astype(int), N - 1)
    k = np.where(t, np.maximum(k, N * 3 // 4), np.minimum(k, N * 3 // 4 - 1)); col[m], top[m] = k, t
ok = col >= 0; ps = ok & (X.whtr < .5).to_numpy()
out = {"n": int(ok.sum()), "passed_n": int(ps.sum()), "passed_top": int((ps & top).sum()), "all": np.bincount(col[ok], minlength=N).tolist(), "passed": np.bincount(col[ps], minlength=N).tolist()}
assert out["n"] == 11841 and out["passed_n"] == 2532 and out["passed_top"] == 2 == sum(out["passed"][N * 3 // 4:]), out
(E.OUT / "lineup.json").write_text(json.dumps(out)); print({k: v for k, v in out.items() if k not in ("all", "passed")}, "tallest column", max(out["all"])); print(out["passed"])
