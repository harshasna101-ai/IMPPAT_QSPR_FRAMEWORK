"""Step 4:
structural groups behind the heteroscedastic / heavy-tailed residuals (working-set CV residuals)."""
import numpy as np, pandas as pd
from rdkit import Chem
from scipy.stats import fisher_exact
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.tools.tools import add_constant
from common import *

m, W, B = load()
P = pd.read_pickle(OUT / "main.pkl")["preds"]


def largest(s):
    return max(Chem.GetMolFrags(Chem.MolFromSmiles(s), asMols=True), key=lambda x: x.GetNumHeavyAtoms())


def flags(s):
    mol = largest(s)
    rings = mol.GetRingInfo().AtomRings()
    z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    return {"Macrocycle (ring >= 12 atoms)": any(len(r) >= 12 for r in rings),
            "Heteroatom-rich (>= 35% of heavy atoms)": sum(v != 6 for v in z) / len(z) >= 0.35,
            "Contains S, P or halogen": any(v in (9, 15, 16, 17, 35, 53) for v in z),
            "Acyclic": len(rings) == 0}


F = pd.DataFrame([flags(s) for s in m.SMILES], index=m.index)
enrich, bp, mae = [], [], []
for t in ALL_TARGETS:
    d = P[("Topo8", t, "CV")].set_index(ID)
    e = d.Observed - d.Pred_Ensemble
    out = (e - e.mean()).abs() > 3 * e.std()  # same definition as r1 (Table S6)
    for g in F.columns:
        a = F.loc[d.index, g]
        tab = [[int((a & out).sum()), int((~a & out).sum())], [int((a & ~out).sum()), int((~a & ~out).sum())]]
        odds, p = fisher_exact(tab)
        enrich.append({"Property": t, "Group": g, "N_group_working": int(a.sum()), "N_extreme": int(out.sum()),
                       "N_extreme_in_group": tab[0][0], "Pct_of_extreme": 100 * a[out].mean(),
                       "Pct_of_rest": 100 * a[~out].mean(), "Odds_ratio": odds, "Fisher_p": p})
    subsets = {"All": np.ones(len(d), bool), "Excluding |residual| > 3 SD": (~out).values,
               "Excluding macrocycles": (~F.loc[d.index, F.columns[0]]).values,
               "Excluding all four groups": (~F.loc[d.index].any(axis=1)).values}
    for lab, k in subsets.items():
        res = het_breuschpagan(e[k].values, add_constant(d.Pred_Ensemble[k].values))
        bp.append({"Property": t, "Subset": lab, "n": int(k.sum()), "BP_LM": res[0], "BP_p": res[1]})
    full = pd.concat([d, P[("Topo8", t, "Blind")].set_index(ID)])
    ae = (full.Observed - full.Pred_Ensemble).abs()
    mac = F.loc[full.index, F.columns[0]]
    mae.append({"Property": t, "N_macrocycles_all": int(mac.sum()), "MAE_macrocycles": ae[mac].mean(),
                "MAE_other": ae[~mac].mean()})

# The crown-ether-type macrocycle discussed in the manuscript
i = "IMPHY016189"
case = []
for t in ALL_TARGETS:
    d = P[("Topo8", t, "CV")].set_index(ID)
    e = d.Observed - d.Pred_Ensemble
    case.append({"Property": t, **d.loc[i].to_dict(), "Residual_in_SD": e[i] / e.std()})
Xw = m.loc[W, PANEL8]
desc = pd.DataFrame({"Descriptor": PANEL8, "IMPHY016189": m.loc[i, PANEL8].values.astype(float),
                     "Working_min": Xw.min().values, "Working_median": Xw.median().values,
                     "Working_max": Xw.max().values,
                     "Percentile": [100 * (Xw[c] < m.loc[i, c]).mean() for c in PANEL8]})

with pd.ExcelWriter(OUT / "residual_structural_groups.xlsx") as x:
    pd.DataFrame(enrich).to_excel(x, sheet_name="Extreme_residual_enrichment", index=False)
    pd.DataFrame(bp).to_excel(x, sheet_name="Breusch_Pagan_subsets", index=False)
    pd.DataFrame(mae).to_excel(x, sheet_name="Macrocycle_MAE", index=False)
    pd.DataFrame(case).to_excel(x, sheet_name="IMPHY016189", index=False)
    desc.to_excel(x, sheet_name="IMPHY016189_descriptors", index=False)
    F.reset_index().to_excel(x, sheet_name="Group_flags", index=False)
pd.set_option("display.width", 220)
print(F.sum().to_string()); print(F.loc[W].sum().to_string())
print(pd.DataFrame(enrich).query("Property in ['Molecular_Weight','Polar_Area_TPSA','Complexity_BertzCT','XLogP_Crippen','Rotatable_Bond_Count','QEDw']").round(5).to_string(index=False))
print(pd.DataFrame(bp).to_string(index=False)); print(pd.DataFrame(mae).round(3).to_string(index=False))
print(desc.to_string(index=False))
