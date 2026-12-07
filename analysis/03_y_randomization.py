"""Step 3: Y-randomization with the SAME pipeline as the primary model
(RF+GB+XGB, 300 estimators each, scaler per fold, identical 5-fold split). Resumable."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
N_PERM = int(sys.argv[1]) if len(sys.argv) > 1 else 100
m, W, B = load()
X = m.loc[W, PANEL8].values
CK = OUT / "yrand_checkpoint.csv"
if not CK.exists():
    CK.write_text("Permutation,Property,R2\n")

def one(k, j, t):
    # one reproducible permutation per (permutation index, property)
    y = np.random.default_rng([SEED, k, j]).permutation(m.loc[W, t].values.astype(float))
    return k, t, r2(y, cv_oof(X, y, n_jobs=1).mean(1))

done = set(map(tuple, pd.read_csv(CK)[["Permutation", "Property"]].values.tolist()))
jobs = [(k, j, t) for k in range(1, N_PERM + 1) for j, t in enumerate(ALL_TARGETS) if (k, t) not in done]
gen = Parallel(n_jobs=2, return_as="generator_unordered")(delayed(one)(*a) for a in jobs)
with CK.open("a") as f:
    for n, (k, t, v) in enumerate(gen, 1):
        f.write(f"{k},{t},{v:.10f}\n"); f.flush()
        if n % 45 == 0: print(n, "/", len(jobs), flush=True)

res = pd.read_csv(CK)
res = res[res.Permutation <= N_PERM]
main = pd.read_pickle(OUT / "main.pkl")["perf"]
act = main[(main.Config == "Topo8") & (main.Model == "Ensemble") & (main.Set == "CV")].set_index("Property").R2
s = []
for t in ALL_TARGETS:
    v = res[res.Property == t].R2.values
    assert len(v) == N_PERM
    s.append({"Property": t, "Actual_CV_R2": act[t], "Mean_perm_R2": v.mean(), "SD_perm_R2": v.std(ddof=1),
              "Max_perm_R2": v.max(), "Min_perm_R2": v.min(), "N_perm": N_PERM,
              "p_value": (1 + (v >= act[t]).sum()) / (1 + N_PERM)})
s = pd.DataFrame(s)
with pd.ExcelWriter(OUT / "y_randomization.xlsx") as x:
    s.to_excel(x, sheet_name="Summary", index=False)
    res.sort_values(["Property", "Permutation"]).to_excel(x, sheet_name="All_permutations", index=False)
print(s.round(4).to_string(index=False)); print("DONE")
