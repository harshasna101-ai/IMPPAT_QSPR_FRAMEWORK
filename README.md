<!--
  IMPPAT QSPR Framework
  Project documentation
-->

<div align="center">

# IMPPAT QSPR Framework

### A leakage-conscious ensemble machine-learning workflow for molecular property prediction using topological descriptors

**Research code · Molecular informatics · QSPR · Explainable validation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit-2D6A4F)](https://www.rdkit.org/)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/Boosting-XGBoost-EC6B23)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-See%20data%20terms-lightgrey)](#data-provenance-and-usage)

*A reproducible research repository for analysing the relationship between molecular graph descriptors and physicochemical properties of phytochemicals represented in IMPPAT.*

</div>

---

## Table of contents

- [Project overview](#-project-overview)
- [Research objective](#-research-objective)
- [Dataset and validation design](#-dataset-and-validation-design)
- [Descriptor strategy](#-descriptor-strategy)
- [Machine-learning framework](#-machine-learning-framework)
- [Analysis workflow](#-analysis-workflow)
- [Repository structure](#-repository-structure)
- [Getting started](#-getting-started)
- [Running the analysis](#-running-the-analysis)
- [Outputs and interpretation](#-outputs-and-interpretation)
- [Reproducibility notes](#-reproducibility-notes)
- [Technology stack](#-technology-stack)
- [Data provenance and usage](#-data-provenance-and-usage)
- [Limitations and responsible interpretation](#-limitations-and-responsible-interpretation)
- [Citation and acknowledgement](#-citation-and-acknowledgement)

---

## 🔬 Project overview

This repository contains code, input tables and analysis outputs for the research project:

> **“A Leakage-Free Ensemble Machine-Learning QSPR Framework Using Topological Indices for Predicting Physicochemical Properties of 1,335 Indian Medicinal Plant Phytochemicals.”**

The project investigates whether a compact set of graph-theoretic molecular descriptors can support quantitative structure–property relationship (QSPR) modelling for a collection of 1,335 phytochemicals.

The consolidated analysis compares topological descriptors with an RDKit-derived descriptor benchmark and evaluates model behaviour using cross-validation, a separate blind set, repeated hold-outs, Y-randomization, residual diagnostics and applicability-domain analysis.

### At a glance

| Component | Repository-supported description |
|---|---|
| Compound collection | 1,335 phytochemicals |
| Working set | 1,202 compounds |
| Blind validation set | 133 compounds |
| Primary descriptor panel | 8 topological descriptors |
| Additional comparison | 9-descriptor topological panel and RDKit-derived panels |
| Predictors | Random Forest, Gradient Boosting, XGBoost |
| Ensemble | Arithmetic mean of the three model predictions |
| Main validation | 5-fold shuffled cross-validation and a separate blind set |
| Additional checks | 50 repeated hold-outs, Y-randomization, residual and AD diagnostics |

---

## 🎯 Research objective

The central objective is to develop and evaluate a QSPR workflow that maps molecular structure information to selected physicochemical properties.

The analysis is organised around the following questions:

1. **Descriptor representation:** Can a compact topological descriptor panel represent useful structural information for QSPR modelling?
2. **Predictive performance:** How do RF, GB, XGB and their mean ensemble perform across the target properties?
3. **Generalisation:** How does the fitted workflow perform on compounds held outside the working set?
4. **Benchmarking:** How do the topological descriptor models compare with RDKit-derived descriptor alternatives?
5. **Model reliability:** Are the observed relationships stronger than chance, and where do residual patterns or applicability-domain limitations occur?
6. **Chemical interpretation:** Are certain structural groups associated with unusually large prediction residuals?

The repository contains analysis code and result workbooks for these investigations. It should be treated as a research workflow, not as a clinical, toxicological or experimental substitute.

---

## 🧪 Dataset and validation design

The consolidated scripts load the master compound table and construct the QEDw target from the corresponding QEDw workbook. Compound identifiers are used to align records across files.

| Partition | Number of compounds | Role |
|---|---:|---|
| Working set | 1,202 | Model fitting and 5-fold out-of-fold evaluation |
| Blind set | 133 | Separate evaluation after fitting on the working set |
| **Total** | **1,335** | Full compound collection |

The working and blind identifiers are read from the checked-in source workbooks. The shared loader asserts that the partitions contain the expected number of compounds and do not overlap.

### Modelled properties

The consolidated workflow evaluates the following nine targets:

| Target in code | Property |
|---|---|
| `Molecular_Weight` | Molecular weight |
| `Polar_Area_TPSA` | Topological polar surface area (TPSA) |
| `Complexity_BertzCT` | BertzCT molecular complexity |
| `XLogP_Crippen` | Crippen XLogP |
| `Heavy_Atom_Count` | Heavy-atom count |
| `H_Bond_Donor_Count` | Hydrogen-bond donor count |
| `H_Bond_Acceptor_Count` | Hydrogen-bond acceptor count |
| `Rotatable_Bond_Count` | Rotatable-bond count |
| `QEDw` | Weighted quantitative estimate of drug-likeness target used by this project |

The eight physicochemical targets and QEDw are evaluated in the primary topological workflow. The RDKit benchmark in the consolidated script is evaluated for the eight physicochemical targets.

---

## 🧬 Descriptor strategy

### Topological descriptors

The shared analysis module defines a nine-descriptor candidate panel:

- Narumi–Katayama index
- Multiplicative Zagreb 1
- Mostar index
- Szeged index
- Spectral radius
- Average eccentricity
- Sigma index
- Balaban J index
- Multiplicative Zagreb 2

The primary eight-descriptor panel excludes `Multiplicative_Zagreb1`, because the code documents that it is exactly the square of the Narumi–Katayama index. The nine-descriptor panel is retained as a comparison configuration.

### RDKit benchmark

The main analysis script calculates an RDKit descriptor candidate pool from molecular structures. It applies iterative VIF-based pruning to reduce descriptor collinearity and evaluates the resulting RDKit panel alongside a size-matched alternative.

The RDKit candidate pool includes molecular, surface-area, connectivity, ring, aromaticity, heteroatom and related descriptors. The exact retained panel is generated by the script and written to the diagnostics workbook; it is not hard-coded as a fixed scientific conclusion in this README.

---

## 🤖 Machine-learning framework

The consolidated modelling pipeline uses three tree-based regression algorithms:

| Model | Implementation |
|---|---|
| Random Forest (RF) | `RandomForestRegressor` |
| Gradient Boosting (GB) | `GradientBoostingRegressor` |
| Extreme Gradient Boosting (XGB) | `XGBRegressor` |

Each model is configured with **300 estimators** and the shared random seed. The ensemble prediction is the arithmetic mean of the RF, GB and XGB predictions:

```text
Ensemble prediction = (Prediction_RF + Prediction_GB + Prediction_XGB) / 3
```

### Scaling and cross-validation

- A `StandardScaler` is fitted on the training portion only.
- The fitted scaler is then applied to that fold's training and validation data.
- Five-fold cross-validation uses shuffled `KFold` partitions with random state 42.
- Out-of-fold predictions are assembled for the working set.
- For blind validation, the scaler and models are fitted on the complete working set before predictions are generated for the 133 blind compounds.

This train-fold-only scaling is an important part of the workflow's effort to avoid information leakage during preprocessing.

### Evaluation metrics

The scripts report:

- **R²** — coefficient of determination
- **RMSE** — root mean squared error
- **MAE** — mean absolute error

Bootstrap intervals are also calculated for blind-set R² in the main consolidated analysis.

---

## 🧭 Analysis workflow

The repository contains two related layers of code:

1. **Consolidated analysis scripts** in `analysis/`: a reproducible sequence that uses the data stored in `analysis/data/`.
2. **Step-wise research scripts** in the repository root: the broader numbered workflow retained from the project development process. Some of these scripts refer to intermediate files and environment-specific paths from earlier stages; inspect their input paths before attempting to run them independently.

### Consolidated analysis sequence

| Order | Script | What it does | Main output |
|---:|---|---|---|
| 1 | `01_main_models.py` | Fits topological and RDKit configurations; generates CV and blind predictions; computes bootstrap intervals, residual diagnostics, VIF summaries and applicability-domain diagnostics | `results/models_diagnostics.xlsx` and `results/main.pkl` |
| 2 | `02_repeated_holdout.py` | Evaluates 50 alternative molecular-weight-quartile-stratified hold-outs using seeds 100–149 | `results/repeated_holdout.xlsx` |
| 3 | `03_y_randomization.py` | Runs full-pipeline Y-randomization using the same modelling pipeline; saves a checkpoint so completed permutations can be resumed | `results/y_randomization.xlsx` and `results/yrand_checkpoint.csv` |
| 4 | `04_residual_groups.py` | Examines structural groups associated with extreme residuals and performs subset residual diagnostics | `results/residual_structural_groups.xlsx` |
| 5 | `05_figures.py` | Regenerates publication-style figures and the graphical abstract | `figures/` |
| 6 | `06_vif_order_sensitivity.py` | Examines sensitivity of VIF-based descriptor pruning to descriptor order | `results/vif_order_sensitivity.xlsx` |

**Important:** Run the scripts from the `analysis/` directory. Scripts 2–4 and 6 depend on intermediate results created by the main analysis. Run script 1 first.

### Broader step-wise research scripts

The root directory also retains scripts covering earlier and additional project stages, including:

- Data assembly and cleaning
- Descriptor and modelling pipelines
- Model diagnostics and Y-randomization
- Applicability-domain analysis
- RDKit descriptor generation and benchmarking
- QEDw modelling
- Compound prioritisation
- Final integrated result compilation

These files preserve the wider research workflow. Their original input/output assumptions may differ from the self-contained consolidated `analysis/` workflow documented above.

---

## 📁 Repository structure

```text
IMPPAT_QSPR_FRAMEWORK/
│
├── README.md
├── requirements.txt
├── CodeSteps1to20_1335.zip
│
├── analysis/
│   ├── common.py
│   ├── 01_main_models.py
│   ├── 02_repeated_holdout.py
│   ├── 03_y_randomization.py
│   ├── 04_residual_groups.py
│   ├── 05_figures.py
│   ├── 06_vif_order_sensitivity.py
│   │
│   ├── data/
│   │   ├── README.md
│   │   ├── imppat_master.csv
│   │   ├── IMPPAT_Gapfill_Analysis.xlsx
│   │   ├── IMPPAT_PCA_Bootstrap_1000.xlsx
│   │   ├── IMPPAT_Step11_Blind_Validation.xlsx
│   │   ├── IMPPAT_Step18_QEDw_Modelling.xlsx
│   │   ├── IMPPAT_Step9_10_CV_Results.xlsx
│   │   ├── IMPPAT_VIF_Selected_Descriptors.xlsx
│   │   └── Table3_VIF_PCA_Bootstrap_Comparison.xlsx
│   │
│   ├── results/
│   │   ├── models_diagnostics.xlsx
│   │   ├── repeated_holdout.xlsx
│   │   ├── residual_structural_groups.xlsx
│   │   ├── vif_order_sensitivity.xlsx
│   │   ├── y_randomization.xlsx
│   │   └── panel8_correlation.csv
│   │
│   └── figures/                 # Generated when the figure script is run
│
├── step1_data_assembly.py
├── step3_4_pipeline.py
├── step9_10_11_modeling.py
├── step12_13_diagnostics.py
├── step14_yrandomization.py
├── step15_williams_ad.py
├── step16a_rdkit_descriptors.py
├── step16b_rdkit_vif.py
├── step16c_rdkit_models.py
├── step17_best_model.py
├── step18_qedw_modelling.py
├── step19_prioritization_v2.py
├── step20_final_integration.py
├── bootstrap_blind_r2_full.py
├── yrand_aggregate.py
└── yrand_one_property.py
```

The `analysis/data/` folder includes additional Excel workbooks beyond the abbreviated tree above. The `analysis/results/` folder contains generated or retained analysis outputs.

---

## ⚙️ Getting started

### 1. Clone the repository

```bash
git clone https://github.com/harshasna101-ai/IMPPAT_QSPR_FRAMEWORK.git
cd IMPPAT_QSPR_FRAMEWORK
```

### 2. Create a Python environment

Python 3.10 or newer is recommended for a modern scientific Python environment.

Using Conda:

```bash
conda create -n imppat-qspr python=3.11 -y
conda activate imppat-qspr
```

### 3. Install dependencies

The repository's `requirements.txt` lists:

```text
numpy
pandas
scipy
scikit-learn
xgboost
statsmodels
rdkit
networkx
matplotlib
openpyxl
joblib
```

Install the listed packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

RDKit installation can be platform-dependent. If pip installation fails, install RDKit from conda-forge in the active environment:

```bash
conda install -c conda-forge rdkit
```

### 4. Verify the environment

```bash
python -c "import numpy, pandas, sklearn, xgboost, statsmodels, rdkit; print('Environment ready')"
```

---

## ▶️ Running the analysis

Open a terminal at the repository root, activate the environment, and move into the consolidated analysis directory:

```bash
cd analysis
```

### Step 1 — Main modelling and diagnostics

```bash
python 01_main_models.py
```

This is the required first step. It loads the checked-in data, fits the model configurations and writes the main intermediate prediction object and diagnostics workbook to `results/`.

### Step 2 — Repeated hold-out validation

```bash
python 02_repeated_holdout.py
```

Runs 50 alternative hold-out partitions (seeds 100–149), stratified by molecular-weight quartile. The primary blind set is separate from these alternative splits.

### Step 3 — Y-randomization

```bash
python 03_y_randomization.py 100
```

The optional integer argument specifies the number of permutations. The default is 100. This is a computationally intensive analysis because each permutation repeats the cross-validation modelling pipeline. Progress is checkpointed in `results/yrand_checkpoint.csv`, allowing completed permutation/property pairs to be reused on a subsequent run.

### Step 4 — Residual structural-group analysis

```bash
python 04_residual_groups.py
```

Requires the intermediate predictions from Step 1.

### Step 5 — Figures and graphical abstract

Generate all available figures:

```bash
python 05_figures.py
```

Generate selected figures (for example, figures 1, 2 and 3):

```bash
python 05_figures.py 1 2 3
```

Generate the graphical abstract:

```bash
python 05_figures.py ga
```

The figure script is configured to save figures at 600 dpi.

### Step 6 — VIF order sensitivity

```bash
python 06_vif_order_sensitivity.py
```

Requires the analysis data and the expected preceding workflow context. Outputs are written under `analysis/results/`.

### Run order summary

```text
01_main_models.py
       │
       ├── 02_repeated_holdout.py
       ├── 03_y_randomization.py
       ├── 04_residual_groups.py
       ├── 05_figures.py
       └── 06_vif_order_sensitivity.py
```

Run the main script before the downstream analyses. The Y-randomization stage may take considerably longer than the other stages.

---

## 📊 Outputs and interpretation

The consolidated workflow writes its outputs to `analysis/results/`.

| Output | Contents |
|---|---|
| `models_diagnostics.xlsx` | Performance metrics by descriptor configuration, property, validation set and model; blind R² bootstrap intervals; residual diagnostics; applicability-domain summaries and compound-level values; VIF and descriptor-pruning information; prediction tables |
| `repeated_holdout.xlsx` | Summary statistics across 50 alternative hold-outs and results for individual splits |
| `y_randomization.xlsx` | Actual versus randomized CV R² summaries and individual permutation results |
| `yrand_checkpoint.csv` | Checkpoint records used to resume Y-randomization |
| `residual_structural_groups.xlsx` | Structural-group enrichment, Breusch–Pagan subset tests, macrocycle error summaries and the documented compound case analysis |
| `vif_order_sensitivity.xlsx` | Results of descriptor-order sensitivity analysis |
| `panel8_correlation.csv` | Correlation information for the primary descriptor panel |
| `main.pkl` | Intermediate Python object containing predictions, performance data and RDKit descriptor information |

### How to read the results

- Compare **CV** and **Blind** results; they represent different evaluation settings.
- Read R² together with RMSE and MAE. A single metric does not fully describe prediction error.
- Interpret bootstrap intervals as uncertainty summaries for the blind-set R² calculation used in the script.
- Use repeated hold-outs to examine sensitivity to alternative data partitions.
- Use Y-randomization to test whether comparable performance can arise after target randomization.
- Use residual diagnostics to inspect error distribution and heteroscedasticity signals.
- Use applicability-domain diagnostics to identify compounds with high leverage and/or large standardized residuals.

Do not infer a result from the existence of an output file alone. Open the relevant workbook sheets and inspect the values, definitions and sample sizes before reporting a scientific conclusion.

---

## 🔁 Reproducibility notes

The consolidated workflow centralises shared definitions in `analysis/common.py`.

- Shared random seed: **42**
- Cross-validation: **5-fold shuffled KFold**
- Model estimators: **300 per base learner**
- Primary split: **1,202 working / 133 blind compounds**
- Repeated hold-out seeds: **100–149**
- Y-randomization: **100 permutations by default**
- Blind R² bootstrap: **10,000 resamples** in the main modelling script

The scripts use fixed random seeds for the main modelling and resampling operations. Small numerical differences may still occur across operating systems, processor configurations and library versions.

For a reproducible record, retain the Python version, package versions, command used, date of execution and generated result workbooks alongside any reported result.

---

## 🧰 Technology stack

| Technology | Role in this repository |
|---|---|
| Python | Research workflow and scripting |
| NumPy | Numerical operations |
| pandas | Tabular data processing and Excel/CSV I/O |
| scikit-learn | Scaling, cross-validation and RF/GB regression |
| XGBoost | Gradient-boosted regression |
| RDKit | Molecular parsing and descriptor calculation |
| SciPy | Statistical tests and numerical utilities |
| statsmodels | VIF and residual diagnostic calculations |
| Matplotlib | Research figures |
| openpyxl | Excel workbook support |
| joblib | Parallel execution and model workflow support |
| NetworkX | Listed project dependency for graph-related operations |

---

## 📚 Data provenance and usage

The repository's data documentation states that molecular structures and identifiers originate from **IMPPAT**. The dataset files are included in `analysis/data/` for the current research workflow, but their presence in this GitHub repository does not itself grant redistribution rights.

**Before redistributing, re-hosting or reusing the underlying IMPPAT data, review the applicable IMPPAT terms of use and attribution requirements.** If public redistribution is not permitted, remove the source data from the public repository and provide instructions for obtaining it through the authorised source instead.

The repository does not currently declare a general open-source software licence. Do not assume that the code or underlying data may be reused without conditions; clarify the intended code licence and the separate dataset permissions before external reuse.

---

## ⚠️ Limitations and responsible interpretation

- QSPR predictions are computational estimates and should not be treated as experimental measurements.
- A blind-set evaluation is evidence about the specific held-out compounds and split used here; it does not guarantee performance on every future chemical series.
- Applicability-domain flags and residual diagnostics are aids to interpretation, not proof that a prediction is correct or incorrect.
- Structural novelty and drug-likeness prioritisation should not be equated with biological activity, safety, efficacy or clinical suitability.
- Re-running legacy root-level scripts may require intermediate files or path adjustments from their original execution environment.
- Always inspect the code, input provenance and workbook definitions before using outputs in a publication or downstream decision.

---

## 📝 Citation and acknowledgement

If you use this repository in academic work, cite the associated research manuscript or publication when its final bibliographic details are available, and acknowledge IMPPAT as the source of the molecular structures and identifiers in accordance with its terms.

**Research title:**  
*A Leakage-Free Ensemble Machine-Learning QSPR Framework Using Topological Indices for Predicting Physicochemical Properties of 1,335 Indian Medicinal Plant Phytochemicals.*

Please add the final author list, journal or conference, year, DOI and formal data citation here when confirmed. These details have intentionally not been fabricated.

---

<div align="center">

**IMPPAT QSPR Framework**

*Computational chemistry · Topological descriptors · Ensemble learning · Model validation*

[Repository](https://github.com/harshasna101-ai/IMPPAT_QSPR_FRAMEWORK) · [Issues](https://github.com/harshasna101-ai/IMPPAT_QSPR_FRAMEWORK/issues)

</div>
