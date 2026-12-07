"""Shared data loading and model definitions for the analyses (seed 42)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
ID = "IMPPAT Phytochemical identifier"
SEED = 42
TARGETS = ["Molecular_Weight", "Polar_Area_TPSA", "Complexity_BertzCT", "XLogP_Crippen",
           "Heavy_Atom_Count", "H_Bond_Donor_Count", "H_Bond_Acceptor_Count", "Rotatable_Bond_Count"]
ALL_TARGETS = TARGETS + ["QEDw"]
# Multiplicative_Zagreb1 = Narumi_Katayama_index**2 exactly, so it is removed from the VIF panel.
PANEL9 = ["Narumi_Katayama_index", "Multiplicative_Zagreb1", "Mostar_index", "Szeged_index",
          "Spectral_radius", "Average_eccentricity", "Sigma_index", "Balaban_J_index",
          "Multiplicative_Zagreb2"]
PANEL8 = [d for d in PANEL9 if d != "Multiplicative_Zagreb1"]
MODELS = ["RF", "GB", "XGB"]


def load():
    """Return (table indexed by ID, working IDs in file order, blind IDs)."""
    m = pd.read_csv(DATA / "imppat_master.csv").set_index(ID)
    q = pd.read_excel(DATA / "IMPPAT_Step18_QEDw_Modelling.xlsx", "QEDw_All_1335").set_index(ID)
    m["QEDw"] = q.loc[m.index, "QEDw"]
    w = pd.read_excel(DATA / "IMPPAT_Step9_10_CV_Results.xlsx", "OOF_Molecular_Weight")[ID].tolist()
    b = pd.read_excel(DATA / "IMPPAT_Step11_Blind_Validation.xlsx", "Blind_Molecular_Weight")[ID].tolist()
    assert len(w) == 1202 and len(b) == 133 and not set(w) & set(b)
    return m, w, b


def fit_predict(Xtr, ytr, Xte, n_jobs=-1):
    """Scaler fitted on training data only; RF, GB, XGB with 300 estimators; returns (n_test, 3)."""
    sc = StandardScaler().fit(Xtr)
    a, z = sc.transform(Xtr), sc.transform(Xte)
    models = (RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=n_jobs),
              GradientBoostingRegressor(n_estimators=300, random_state=SEED),
              XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=1 if n_jobs == 1 else n_jobs,
                           objective="reg:squarederror", verbosity=0))
    return np.column_stack([m.fit(a, ytr).predict(z) for m in models])


def cv_oof(X, y, n_jobs=-1):
    oof = np.zeros((len(y), 3))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(X):
        oof[te] = fit_predict(X[tr], y[tr], X[te], n_jobs)
    return oof


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2)
