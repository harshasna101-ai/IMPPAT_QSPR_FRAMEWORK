"""Step 5: regenerate Figures 1-11 (600 dpi, no in-figure titles) and the graphical abstract.
Usage: python 05_figures.py [figure numbers ... | ga]   (default: everything available)"""
import sys
import matplotlib.ticker
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch
from rdkit import Chem
from common import *

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00916f", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"Molecular_Weight": "Molecular weight", "Polar_Area_TPSA": "TPSA", "Complexity_BertzCT": "Complexity (BertzCT)",
        "XLogP_Crippen": "XLogP (Crippen)", "Heavy_Atom_Count": "Heavy-atom count",
        "H_Bond_Donor_Count": "H-bond donor count", "H_Bond_Acceptor_Count": "H-bond acceptor count",
        "Rotatable_Bond_Count": "Rotatable-bond count", "QEDw": "QEDw (composite)"}
DNAME = {"Narumi_Katayama_index": "Narumi–Katayama", "Multiplicative_Zagreb1": "Mult. Zagreb 1",
         "Mostar_index": "Mostar", "Szeged_index": "Szeged", "Spectral_radius": "Spectral radius",
         "Average_eccentricity": "Avg. eccentricity", "Sigma_index": "Sigma", "Balaban_J_index": "Balaban J",
         "Multiplicative_Zagreb2": "Mult. Zagreb 2"}
nice = lambda d: DNAME.get(d, d.replace("_", " "))
LET = "abcdefghi"
m, W, B = load()


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name, flush=True)


def grid():
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 7.0), constrained_layout=True)
    return fig, ax.ravel()


def preds(t, s):
    return pd.read_pickle(OUT / "main.pkl")["preds"][("Topo8", t, s)]


def macro_ids():
    out = set()
    for i, s in m.SMILES.items():
        mol = max(Chem.GetMolFrags(Chem.MolFromSmiles(s), asMols=True), key=lambda x: x.GetNumHeavyAtoms())
        if any(len(r) >= 12 for r in mol.GetRingInfo().AtomRings()):
            out.add(i)
    return out


def fig1():
    v = pd.read_excel(DATA / "IMPPAT_VIF_Selected_Descriptors.xlsx", 0)
    t = pd.read_excel(OUT / "models_diagnostics.xlsx", "Topo8_VIF")
    final8 = dict(zip(t.iloc[:, 0], t.iloc[:, 1]))
    rem = v[v["Removal order"].notna()].sort_values("Removal order")
    pm1 = v[v.Descriptor == "Multiplicative_Zagreb1"]
    keep = v[v.Descriptor.isin(final8)].sort_values("Final VIF", ascending=False)
    d = pd.concat([rem, pm1, keep])
    cap = 1e7
    ini = np.minimum(d["Initial VIF"].values, cap)
    fin = np.array([final8.get(r.Descriptor, min(r["Final VIF"], cap)) for _, r in d.iterrows()])
    col = [AQUA if x in final8 else (ORANGE if x == "Multiplicative_Zagreb1" else BLUE) for x in d.Descriptor]
    fig, a = plt.subplots(figsize=(7.2, 3.7), constrained_layout=True)
    x = np.arange(len(d))
    a.bar(x - 0.21, ini, 0.38, color=GREY)
    a.bar(x + 0.21, fin, 0.38, color=col)
    for k in x:
        if d["Initial VIF"].values[k] >= cap:
            a.text(k - 0.21, cap * 1.15, "∞", ha="center", va="bottom", fontsize=5, color=MUTED)
    a.axhline(10, color=INK, ls="--", lw=0.7)
    a.set_yscale("log"); a.set_ylim(0.7, 5e7); a.set_xlim(-0.8, len(d) - 0.2)
    a.set_xticks(x, [nice(s) for s in d.Descriptor], rotation=90, fontsize=5.2)
    a.set_ylabel("Variance inflation factor (log scale; capped at 10⁷)")
    a.legend(handles=[Patch(color=GREY, label="Initial VIF"), Patch(color=BLUE, label="VIF at removal (VIF > 10)"),
                      Patch(color=ORANGE, label="Removed: exact dependence (PM1 = NK²)"),
                      Patch(color=AQUA, label="Final eight-descriptor panel"),
                      Line2D([], [], color=INK, ls="--", lw=0.7, label="VIF = 10")],
             frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "Figure1_VIF_reduction")


def fig2():
    b = pd.read_excel(DATA / "IMPPAT_PCA_Bootstrap_1000.xlsx", 0).sort_values("Mean PCA Importance")
    col = [AQUA if x in PANEL8 else (ORANGE if x == "Multiplicative_Zagreb1" else BLUE) for x in b.Descriptor]
    fig, a = plt.subplots(figsize=(5.2, 6.8), constrained_layout=True)
    y = np.arange(len(b))
    err = [b["Mean PCA Importance"] - b["95% CI Lower"], b["95% CI Upper"] - b["Mean PCA Importance"]]
    a.barh(y, b["Mean PCA Importance"], 0.72, color=col)
    a.errorbar(b["Mean PCA Importance"], y, xerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2)
    a.set_yticks(y, [nice(s) for s in b.Descriptor], fontsize=5.4)
    a.set_ylim(-0.7, len(b) - 0.3)
    a.set_xlabel("Mean bootstrap PCA importance (95% CI; 1,000 iterations)")
    a.legend(handles=[Patch(color=AQUA, label="Final eight-descriptor panel"),
                      Patch(color=ORANGE, label="Mult. Zagreb 1 (removed, PM1 = NK²)"),
                      Patch(color=BLUE, label="Removed by VIF pruning")], frameon=False,
             loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    save(fig, "Figure2_bootstrap_ranking")


def fig3():
    b = pd.read_excel(DATA / "IMPPAT_PCA_Bootstrap_1000.xlsx", 0)
    x, y = b["Single-run PCA Rank (Step 5)"], b["Bootstrap Rank"]
    fig, a = plt.subplots(figsize=(4.6, 4.4), constrained_layout=True)
    a.plot([0, 45], [0, 45], ls="--", color=MUTED, lw=0.7, label="Perfect agreement")
    k = b.Descriptor.isin(PANEL8)
    p = b.Descriptor == "Multiplicative_Zagreb1"
    a.scatter(x[~k & ~p], y[~k & ~p], s=14, color=BLUE, label="Removed by VIF pruning", zorder=3)
    a.scatter(x[k], y[k], s=18, color=AQUA, label="Final eight-descriptor panel", zorder=4)
    a.scatter(x[p], y[p], s=18, color=ORANGE, marker="D", label="Mult. Zagreb 1 (removed, PM1 = NK²)", zorder=4)
    lab = b[k].sort_values("Bootstrap Rank")
    for n, (_, r) in enumerate(lab.iterrows()):
        a.annotate(nice(r.Descriptor), (r["Single-run PCA Rank (Step 5)"], r["Bootstrap Rank"]),
                   xytext=(47, 20 + n * 3.4), fontsize=5.8, va="center",
                   arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
    a.set_xlim(0, 58); a.set_ylim(0, 47)
    a.set_xlabel("Single-run PCA importance rank"); a.set_ylabel("Bootstrap mean-importance rank (n = 1,000)")
    a.legend(frameon=False, loc="upper left")
    save(fig, "Figure3_rank_concordance")


def fig4():
    g = pd.read_excel(DATA / "IMPPAT_Gapfill_Analysis.xlsx", "Parallel_Analysis").head(12)
    x = np.arange(1, len(g) + 1)
    fig, a = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
    a.plot(x, g["Real Eigenvalue"], "-o", color=BLUE, lw=1.4, ms=4, label="Observed eigenvalues")
    a.plot(x, g["Random 95th Percentile Eigenvalue"], "--s", color=ORANGE, lw=1.2, ms=3.5, label="Random data, 95th percentile")
    a.plot(x, g["Random Mean Eigenvalue"], ":^", color=AQUA, lw=1.2, ms=3.5, label="Random data, mean")
    a.axhline(1, color=MUTED, lw=0.7, ls="-.", label="Kaiser criterion (eigenvalue = 1)")
    a.axvline(3.5, color=GREY, lw=0.9, label="Parallel-analysis cut-off (3 components)")
    a.set_xticks(x); a.set_xlabel("Principal component"); a.set_ylabel("Eigenvalue")
    a.legend(frameon=False)
    save(fig, "Figure4_parallel_analysis")


def fig5():
    C = m.loc[W, PANEL8].corr()
    C.to_csv(OUT / "panel8_correlation.csv")
    cmap = LinearSegmentedColormap.from_list("d", ["#1b64be", "#f0efec", "#c0392b"])
    fig, a = plt.subplots(figsize=(4.6, 3.9), constrained_layout=True)
    im = a.imshow(C, cmap=cmap, vmin=-1, vmax=1)
    lab = [nice(d) for d in PANEL8]
    a.set_xticks(range(8), lab, rotation=45, ha="right"); a.set_yticks(range(8), lab)
    for i in range(8):
        for j in range(8):
            v = C.iat[i, j]
            a.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.8,
                   color="white" if abs(v) > 0.55 else INK)
    a.spines[:].set_visible(False); a.tick_params(length=0)
    fig.colorbar(im, ax=a, shrink=0.85, label="Pearson r")
    save(fig, "Figure5_correlation_heatmap")


def obs_pred(s, color, name):
    perf = pd.read_pickle(OUT / "main.pkl")["perf"]
    fig, ax = grid()
    for k, t in enumerate(ALL_TARGETS):
        a, d = ax[k], preds(t, s)
        r = perf[(perf.Config == "Topo8") & (perf.Property == t) & (perf.Set == s) & (perf.Model == "Ensemble")].iloc[0]
        a.scatter(d.Observed, d.Pred_Ensemble, s=5 if s == "CV" else 9, color=color, alpha=0.5, lw=0)
        lo, hi = min(d.Observed.min(), d.Pred_Ensemble.min()), max(d.Observed.max(), d.Pred_Ensemble.max())
        pad = 0.04 * (hi - lo)
        a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color=INK, lw=0.6)
        a.set_xlim(lo - pad, hi + pad); a.set_ylim(lo - pad, hi + pad); a.set_box_aspect(1)
        fm = lambda v: f"{v:.3f}" if v < 10 else f"{v:.2f}"
        a.text(0.04, 0.96, f"R² = {r.R2:.3f}\nRMSE = {fm(r.RMSE)}\nn = {len(d):,}", transform=a.transAxes, va="top", fontsize=5.8)
        a.set_title(f"({LET[k]}) {NAME[t]}")
        a.set_xlabel("Observed"); a.set_ylabel("Predicted")
    save(fig, name)


def fig6():
    obs_pred("CV", BLUE, "Figure6_obs_pred_CV")


def fig7():
    obs_pred("Blind", ORANGE, "Figure7_obs_pred_blind")


def fig8():
    mac = macro_ids()
    fig, ax = grid()
    for k, t in enumerate(ALL_TARGETS):
        a, d = ax[k], preds(t, "CV")
        e = d.Observed - d.Pred_Ensemble
        f = d[ID].isin(mac)
        a.scatter(d.Pred_Ensemble[~f], e[~f], s=4, color=BLUE, alpha=0.45, lw=0)
        a.scatter(d.Pred_Ensemble[f], e[f], s=11, color=ORANGE, marker="D", lw=0)
        a.axhline(0, color=INK, lw=0.6)
        for z in (-3, 3):
            a.axhline(z * e.std(), color=MUTED, lw=0.7, ls="--")
        a.set_title(f"({LET[k]}) {NAME[t]}")
        a.set_xlabel("Predicted"); a.set_ylabel("Residual (observed − predicted)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=3.5, label="Other compounds"),
                        Line2D([], [], marker="D", ls="", color=ORANGE, ms=3.5, label="Macrocycles (ring ≥ 12 atoms)"),
                        Line2D([], [], color=MUTED, ls="--", lw=0.7, label="±3 SD of residuals")],
               loc="outside upper center", ncol=3, frameon=False)
    save(fig, "Figure8_residuals_vs_predicted")


def fig9():
    fig, ax = grid()
    for k, t in enumerate(ALL_TARGETS):
        a, d = ax[k], preds(t, "CV")
        a.hist(d.Observed - d.Pred_Ensemble, bins=45, color=BLUE, edgecolor="white", lw=0.25)
        a.set_yscale("log")
        a.set_title(f"({LET[k]}) {NAME[t]}")
        a.set_xlabel("Residual (observed − predicted)"); a.set_ylabel("Count (log scale)")
    save(fig, "Figure9_residual_distributions")


def fig10():
    s = pd.read_excel(OUT / "y_randomization.xlsx", "Summary").set_index("Property")
    allp = pd.read_excel(OUT / "y_randomization.xlsx", "All_permutations")
    fig, ax = grid()
    for k, t in enumerate(ALL_TARGETS):
        a = ax[k]
        v = allp[allp.Property == t].R2
        a.hist(v, bins=18, color=GREY, edgecolor="white", lw=0.3)
        a.set_ylim(0, np.histogram(v, bins=18)[0].max() * 1.4); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        a.axvline(v.mean(), ymax=0.76, color=INK, lw=0.8, ls="--")
        a.axvline(s.Actual_CV_R2[t], ymax=0.76, color=ORANGE, lw=1.4)
        a.set_xlim(v.min() - 0.08, 1.08)
        a.text(0.5, 0.97, f"Actual = {s.Actual_CV_R2[t]:.3f}\nPermuted mean = {v.mean():.3f}".replace("-", "−"),
               transform=a.transAxes, va="top", ha="center", fontsize=5.8)
        a.set_title(f"({LET[k]}) {NAME[t]}")
        a.set_xlabel("Cross-validated R²"); a.set_ylabel("Number of permutations")
    fig.legend(handles=[Patch(color=GREY, label="Permuted response (100 permutations)"),
                        Line2D([], [], color=INK, ls="--", lw=0.8, label="Permuted mean"),
                        Line2D([], [], color=ORANGE, lw=1.4, label="Actual response")],
               loc="outside upper center", ncol=3, frameon=False)
    save(fig, "Figure10_y_randomization")


def fig11():
    ad = pd.read_excel(OUT / "models_diagnostics.xlsx", "AD_compounds")
    hstar = 3 * (len(PANEL8) + 1) / len(W)
    fig, ax = grid()
    for k, t in enumerate(ALL_TARGETS):
        a, d = ax[k], ad[ad.Property == t]
        for s, c, ms in (("Working", BLUE, 4), ("Blind", ORANGE, 6)):
            q = d[d.Set == s]
            a.scatter(q.Leverage, q.Std_residual, s=ms, color=c, alpha=0.55, lw=0)
        a.set_xscale("log")
        a.axvline(hstar, color=INK, lw=0.7, ls="--")
        for z in (-3, 3):
            a.axhline(z, color=MUTED, lw=0.7, ls=":")
        a.set_title(f"({LET[k]}) {NAME[t]}")
        a.set_xlabel("Leverage h (log scale)"); a.set_ylabel("Standardized residual")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=3.5, label="Working set (CV residuals)"),
                        Line2D([], [], marker="o", ls="", color=ORANGE, ms=3.5, label="Blind set"),
                        Line2D([], [], color=INK, ls="--", lw=0.7, label=f"h* = {hstar:.4f}"),
                        Line2D([], [], color=MUTED, ls=":", lw=0.7, label="±3")],
               loc="outside upper center", ncol=4, frameon=False)
    save(fig, "Figure11_williams")


def ga():
    """Graphical abstract, 13 cm x 5.2 cm (Elsevier proportion)."""
    perf = pd.read_pickle(OUT / "main.pkl")["perf"]
    q = perf[perf.Model == "Ensemble"].set_index(["Config", "Property", "Set"]).R2
    order = ["Heavy_Atom_Count", "Molecular_Weight", "Rotatable_Bond_Count", "Complexity_BertzCT",
             "H_Bond_Acceptor_Count", "Polar_Area_TPSA", "XLogP_Crippen", "H_Bond_Donor_Count", "QEDw"]
    short = ["Heavy atoms", "Mol. weight", "Rotatable bonds", "BertzCT", "H-bond acceptors", "TPSA", "XLogP",
             "H-bond donors", "QEDw (composite)"]
    fig = plt.figure(figsize=(13 / 2.54, 5.2 / 2.54))
    left = fig.add_axes([0.0, 0.0, 0.34, 1.0]); left.axis("off"); left.set_xlim(0, 1); left.set_ylim(0, 1)
    steps = ["1,335 IMPPAT phytochemicals\n1,202 working / 133 blind", "44 topological indices\n(2D molecular graph)",
             "VIF < 10 + exact-dependence\ncheck: 8 descriptors", "RF + GB + XGBoost ensemble\n5-fold CV and blind test"]
    for i, s in enumerate(steps):
        y = 0.77 - i * 0.245
        left.add_patch(FancyBboxPatch((0.05, y), 0.9, 0.17, boxstyle="round,pad=0.008,rounding_size=0.03",
                                      fc="#e8f1fc", ec=BLUE, lw=0.7))
        left.text(0.5, y + 0.085, s, ha="center", va="center", fontsize=5.6)
        if i < 3:
            left.annotate("", xy=(0.5, y - 0.07), xytext=(0.5, y - 0.005),
                          arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=7))
    a = fig.add_axes([0.51, 0.17, 0.47, 0.66])
    y = np.arange(len(order))[::-1]
    cv = [q[("Topo8", t, "CV")] for t in order]
    bl = [q[("Topo8", t, "Blind")] for t in order]
    rd = [q.get(("RDKit", t, "CV"), np.nan) for t in order]
    a.barh(y, cv, 0.65, color=[GREY if t == "QEDw" else BLUE for t in order])
    a.plot(bl, y, "o", color=ORANGE, ms=3.2)
    a.plot(rd, y, "|", color=INK, ms=6.5, mew=1.2)
    a.set_yticks(y, short, fontsize=5.6); a.set_xlim(0, 1.02); a.tick_params(length=0, axis="y")
    a.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); a.tick_params(axis="x", labelsize=5.4)
    a.set_xlabel("R²", fontsize=6, labelpad=1)
    fig.text(0.67, 0.985, "Where 2D topological descriptors work, and where they stop", ha="center", va="top",
             fontsize=6.6, fontweight="bold")
    fig.legend(handles=[Patch(color=BLUE, label="Topological, CV"),
                        Line2D([], [], marker="o", ls="", color=ORANGE, ms=3.2, label="Topological, blind"),
                        Line2D([], [], marker="|", ls="", color=INK, ms=6, mew=1.2, label="RDKit benchmark, CV")],
               loc="upper center", bbox_to_anchor=(0.67, 0.925), ncol=3, frameon=False, fontsize=5.3,
               handletextpad=0.3, columnspacing=0.8)
    fig.savefig(FIG / "Graphical_Abstract.png", dpi=600, facecolor="white")
    fig.savefig(FIG / "Graphical_Abstract.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig); print("saved graphical abstract")


funcs = {str(i): globals()[f"fig{i}"] for i in range(1, 12)}
funcs["ga"] = ga
for key in (sys.argv[1:] or funcs):
    if key == "10" and not (OUT / "y_randomization.xlsx").exists():
        print("Figure 10 skipped: Y-randomisation not finished"); continue
    funcs[key]()
