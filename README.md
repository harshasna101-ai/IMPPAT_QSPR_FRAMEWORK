# IMPPAT_QSPR_FRAMEWORK
Code and result tables for "A Leakage-Free Ensemble Machine-Learning QSPR Framework Using Topological Indices for Predicting Physicochemical Properties of 1,335 Indian Medicinal Plant Phytochemicals".

## Layout
- `analysis/` - scripts (run in numeric order) and result tables in `analysis/results/`.
- `analysis/data/` - input files (see `analysis/data/README.md`).
- `requirements.txt` - Python packages. RDKit is easiest to install with conda.

## Analysis (seed 42; 1,202 working / 133 blind compounds)
Run from inside `analysis/`:
| Script | Purpose | Output |
|---|---|---|
| `01_main_models.py` | 8-descriptor topological models, RDKit 9- and 8-descriptor benchmarks, QEDw, residual diagnostics, applicability domain | `results/models_diagnostics.xlsx` |
| `02_repeated_holdout.py` | 50 repeated MW-stratified 90/10 partitions | `results/repeated_holdout.xlsx` |
| `03_y_randomization.py 100` | Full-pipeline Y-randomization (300 estimators, 5-fold, 100 permutations; resumable, long run) | `results/y_randomization.xlsx` |
| `04_residual_groups.py` | Structural groups behind large residuals, Breusch-Pagan after exclusions | `results/residual_structural_groups.xlsx` |
| `05_figures.py <1-11 or ga>` | Figures at 600 dpi and graphical abstract | `analysis/figures/` |
| `06_vif_order_sensitivity.py` | Dependence of VIF pruning on descriptor order | `results/vif_order_sensitivity.xlsx` |

Results are reproducible with the pinned seed; minor numerical differences can occur across library versions.
Structures and identifiers originate from IMPPAT; its terms of use apply to the underlying data.
