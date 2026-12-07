"""Step 6: sensitivity of iterative VIF pruning (centred pipeline) to descriptor column order.
The given column order plus 20 random permutations (seed 42)."""
import warnings
import numpy as np, pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant
from common import *
warnings.filterwarnings("ignore")

m, W, B = load()
cols = m.columns.tolist()
desc = cols[cols.index("First_Zagreb_M1"):cols.index("Bonchev_Trinajstic_info_index") + 1]
assert len(desc) == 44


def prune(order):
    rem = list(order)
    while True:
        X = m.loc[W, rem].astype(float)
        Z = add_constant((X - X.mean()) / X.std(), has_constant="add").values
        with np.errstate(divide="ignore", invalid="ignore"):
            v = pd.Series([variance_inflation_factor(Z, i + 1) for i in range(len(rem))], index=rem)
        if v.max() <= 10:
            return rem
        rem.remove(v.idxmax())


P9 = set(PANEL8) | {"Multiplicative_Zagreb1"}
rng = np.random.default_rng(SEED)
orders = [("given", desc)] + [(f"random_{k:02d}", list(rng.permutation(desc))) for k in range(1, 21)]
rows = []
for name, o in orders:
    s = prune(o)
    rows.append({"Order": name, "N_retained": len(s), "Identical_to_reported_9": set(s) == P9,
                 "Added_vs_reported": ", ".join(sorted(set(s) - P9)),
                 "Missing_vs_reported": ", ".join(sorted(P9 - set(s))), "Panel": ", ".join(sorted(s))})
res = pd.DataFrame(rows)
rnd = res[res.Order != "given"]
always = sorted(set.intersection(*[set(p.split(", ")) for p in rnd.Panel]))
summary = pd.DataFrame({"Random_orders": [len(rnd)], "Reported_panel_recovered": [int(rnd.Identical_to_reported_9.sum())],
                        "Distinct_panels": [rnd.Panel.nunique()], "Retained_in_all": [", ".join(always)]})
with pd.ExcelWriter(OUT / "vif_order_sensitivity.xlsx") as x:
    summary.to_excel(x, sheet_name="Summary", index=False)
    res.to_excel(x, sheet_name="All_orders", index=False)
print(res.drop(columns="Panel").to_string(index=False)); print(summary.T.to_string())
