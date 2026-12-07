"""Step 1: 8-descriptor topological models, fair RDKit benchmark, blind validation,
bootstrap CIs, residual diagnostics and applicability domain."""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tools.tools import add_constant
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen
from rdkit.Chem.MolStandardize import rdMolStandardize
from common import *
RDLogger.DisableLog("rdApp.*")
OUT.mkdir(exist_ok=True)
m, W, B = load()

def vifs(X):
    """Centred VIF (z-scored columns plus intercept), identical for both descriptor families."""
    Z = add_constant(((X - X.mean()) / X.std()).values, has_constant="add")
    with np.errstate(divide="ignore"):
        return pd.Series([variance_inflation_factor(Z, i + 1) for i in range(X.shape[1])], index=X.columns)

# ---- RDKit candidate pool (largest fragment, as for the topological graphs and targets)
CAND = {"MolMR": Crippen.MolMR, "LabuteASA": rdMolDescriptors.CalcLabuteASA, "BalabanJ": Descriptors.BalabanJ,
 "Kappa1": Descriptors.Kappa1, "Kappa2": Descriptors.Kappa2, "Kappa3": Descriptors.Kappa3, "Chi0": Descriptors.Chi0,
 "Chi1": Descriptors.Chi1, "HallKierAlpha": Descriptors.HallKierAlpha, "RingCount": rdMolDescriptors.CalcNumRings,
 "NumAromaticRings": rdMolDescriptors.CalcNumAromaticRings, "FractionCSP3": rdMolDescriptors.CalcFractionCSP3,
 "NumSaturatedRings": rdMolDescriptors.CalcNumSaturatedRings, "NumAliphaticRings": rdMolDescriptors.CalcNumAliphaticRings,
 "NumHeteroatoms": rdMolDescriptors.CalcNumHeteroatoms, "NumValenceElectrons": Descriptors.NumValenceElectrons,
 "NumAromaticHeterocycles": rdMolDescriptors.CalcNumAromaticHeterocycles, "Ipc": Descriptors.Ipc}
lf = rdMolStandardize.LargestFragmentChooser()
rows = []
for smi in m.SMILES:
    mol = Chem.MolFromSmiles(smi)
    if "." in smi: mol = lf.choose(mol)
    rows.append({k: f(mol) for k, f in CAND.items()})
rd = pd.DataFrame(rows, index=m.index)
assert np.isfinite(rd.values).all()
rem, log = list(CAND), []
while True:
    v = vifs(rd.loc[W, rem])
    if v.max() < 10: break
    log.append({"Step": len(log) + 1, "Removed": v.idxmax(), "VIF_at_removal": v.max()}); rem.remove(v.idxmax())
RD_MAIN = rem
v_main = vifs(rd.loc[W, RD_MAIN])
RD8 = [d for d in RD_MAIN if d != v_main.idxmax()] if len(RD_MAIN) == 9 else RD_MAIN
v8 = vifs(m.loc[W, PANEL8])
print("RDKit panel", len(RD_MAIN), RD_MAIN); print("size-matched", len(RD8), RD8); print(v8.round(3))

configs = {"Topo8": (m[PANEL8], ALL_TARGETS), "Topo9": (m[PANEL9], ALL_TARGETS),
           "RDKit": (rd[RD_MAIN], TARGETS), "RDKit8": (rd[RD8], TARGETS)}
perf, preds = [], {}
for name, (Xall, targets) in configs.items():
    Xw, Xb = Xall.loc[W].values, Xall.loc[B].values
    for t in targets:
        yw, yb = m.loc[W, t].values.astype(float), m.loc[B, t].values.astype(float)
        oof, bl = cv_oof(Xw, yw), fit_predict(Xw, yw, Xb)
        for lab, y, p, ids in (("CV", yw, oof, W), ("Blind", yb, bl, B)):
            e = p.mean(1)
            for j, mod in enumerate(MODELS + ["Ensemble"]):
                q = p[:, j] if j < 3 else e
                perf.append({"Config": name, "Property": t, "Set": lab, "Model": mod, "R2": r2(y, q),
                             "RMSE": np.sqrt(np.mean((y - q) ** 2)), "MAE": np.mean(np.abs(y - q))})
            preds[(name, t, lab)] = pd.DataFrame({ID: ids, "Observed": y, "Pred_RF": p[:, 0], "Pred_GB": p[:, 1],
                                                  "Pred_XGB": p[:, 2], "Pred_Ensemble": e})
        print(name, t, "CV %.4f Blind %.4f" % (r2(yw, oof.mean(1)), r2(yb, bl.mean(1))), flush=True)
perf = pd.DataFrame(perf)
pd.to_pickle({"preds": preds, "perf": perf, "rd": rd, "RD_MAIN": RD_MAIN, "RD8": RD8}, OUT / "main.pkl")

# ---- bootstrap 95% CI of blind R2 (10,000 resamples of compounds)
ci = []
for t in ALL_TARGETS:
    d = preds[("Topo8", t, "Blind")]; y, p = d.Observed.values, d.Pred_Ensemble.values
    rng = np.random.default_rng(SEED)
    bs = np.array([r2(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(10000))])
    c = preds[("Topo8", t, "CV")]; cvr = r2(c.Observed.values, c.Pred_Ensemble.values)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ci.append({"Property": t, "CV_R2": cvr, "Blind_R2": r2(y, p), "CI_low": lo, "CI_high": hi,
               "Boot_SE": bs.std(ddof=1), "CV_within_CI": lo <= cvr <= hi})
ci = pd.DataFrame(ci)

# ---- residual diagnostics (Koenker-studentised Breusch-Pagan on fitted values)
res = []
for lab in ("CV", "Blind"):
    for t in ALL_TARGETS:
        d = preds[("Topo8", t, lab)]; e = (d.Observed - d.Pred_Ensemble).values; sd = e.std(ddof=1)
        bp = het_breuschpagan(e, add_constant(d.Pred_Ensemble.values))
        res.append({"Property": t, "Set": lab, "n": len(e), "Mean": e.mean(), "SD": sd, "Skew": stats.skew(e),
                    "ExKurtosis": stats.kurtosis(e), "BP_LM": bp[0], "BP_p": bp[1], "Hetero": bp[1] < 0.05,
                    "N_gt3SD": int((np.abs(e - e.mean()) > 3 * sd).sum())})
res = pd.DataFrame(res)

# ---- applicability domain (leverage fitted on working set; residual / SD of CV residuals)
mu, sg = m.loc[W, PANEL8].mean(), m.loc[W, PANEL8].std()
Zw = ((m.loc[W, PANEL8] - mu) / sg).values; Zall = ((m[PANEL8] - mu) / sg)
G = np.linalg.inv(Zw.T @ Zw)
h = pd.Series(np.einsum("ij,jk,ik->i", Zall.values, G, Zall.values), index=m.index)
hstar = 3 * (len(PANEL8) + 1) / len(W)
ad, adrows = [], []
for t in ALL_TARGETS:
    c, b = preds[("Topo8", t, "CV")], preds[("Topo8", t, "Blind")]
    sd = (c.Observed - c.Pred_Ensemble).std(ddof=1)
    for lab, d in (("Working", c), ("Blind", b)):
        sr = (d.Observed - d.Pred_Ensemble) / sd
        adrows.append(pd.DataFrame({"Property": t, "Set": lab, ID: d[ID], "Leverage": h.loc[d[ID]].values,
                                    "Std_residual": sr.values}))
    x = pd.concat(adrows[-2:]); hi, out = x.Leverage > hstar, x.Std_residual.abs() > 3
    ad.append({"Property": t, "h_star": hstar, "n": len(x), "High_leverage": int(hi.sum()),
               "Response_outliers": int(out.sum()), "Both": int((hi & out).sum()),
               "Normal": int((~hi & ~out).sum()), "Pct_normal": 100 * (~hi & ~out).mean()})
ad, adrows = pd.DataFrame(ad), pd.concat(adrows)

with pd.ExcelWriter(OUT / "models_diagnostics.xlsx") as x:
    perf.to_excel(x, sheet_name="Performance_all", index=False)
    ci.to_excel(x, sheet_name="Blind_R2_bootstrap_CI", index=False)
    res.to_excel(x, sheet_name="Residual_diagnostics", index=False)
    ad.to_excel(x, sheet_name="AD_summary", index=False)
    adrows.to_excel(x, sheet_name="AD_compounds", index=False)
    pd.DataFrame({"Descriptor": v8.index, "VIF": v8.values}).to_excel(x, sheet_name="Topo8_VIF", index=False)
    pd.DataFrame({"Descriptor": RD_MAIN, "VIF": v_main[RD_MAIN].values}).to_excel(x, sheet_name="RDKit_panel_VIF", index=False)
    pd.DataFrame(log).to_excel(x, sheet_name="RDKit_removal_log", index=False)
    for t in ALL_TARGETS:
        for lab in ("CV", "Blind"):
            preds[("Topo8", t, lab)].to_excel(x, sheet_name=f"{lab}_{t}"[:31], index=False)
    for t in TARGETS:
        for lab in ("CV", "Blind"):
            preds[("RDKit", t, lab)].to_excel(x, sheet_name=f"RD_{lab}_{t}"[:31], index=False)
print(ci.round(3).to_string(index=False)); print(res.round(4).to_string(index=False)); print(ad.round(4).to_string(index=False))
print("DONE")
