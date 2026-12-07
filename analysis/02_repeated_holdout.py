"""Step 2: 50 alternative MW-quartile-stratified 90/10 hold-outs (descriptor panel fixed)."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from common import *
m, W, B = load()
q = pd.qcut(m.Molecular_Weight, 4, labels=False)

def one(seed):
    tr, te = train_test_split(m.index.values, test_size=133, random_state=seed, stratify=q.values)
    rows = []
    for t in ALL_TARGETS:
        p = fit_predict(m.loc[tr, PANEL8].values, m.loc[tr, t].values, m.loc[te, PANEL8].values, n_jobs=1).mean(1)
        rows.append({"Split_seed": seed, "Property": t, "Holdout_R2": r2(m.loc[te, t].values, p),
                     "Holdout_SD": m.loc[te, t].std()})
    return rows

# seeds 100-149 (the primary blind set, seed 42, is not among them)
res = pd.DataFrame([r for rows in Parallel(n_jobs=2, verbose=1)(delayed(one)(s) for s in range(100, 150)) for r in rows])
main = pd.read_pickle(OUT / "main.pkl")["perf"]
main = main[(main.Config == "Topo8") & (main.Model == "Ensemble")].set_index(["Property", "Set"]).R2
s = []
for t in ALL_TARGETS:
    v = res[res.Property == t].Holdout_R2
    s.append({"Property": t, "CV_R2": main[(t, "CV")], "Primary_blind_R2": main[(t, "Blind")], "Mean": v.mean(),
              "SD": v.std(), "P2.5": v.quantile(.025), "Median": v.median(), "P97.5": v.quantile(.975),
              "Min": v.min(), "Max": v.max(), "Pct_splits_below_primary": 100 * (v < main[(t, "Blind")]).mean()})
s = pd.DataFrame(s)
with pd.ExcelWriter(OUT / "repeated_holdout.xlsx") as x:
    s.to_excel(x, sheet_name="Summary", index=False); res.to_excel(x, sheet_name="All_splits", index=False)
print(s.round(3).to_string(index=False)); print("DONE")
